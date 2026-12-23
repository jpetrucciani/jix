use std::alloc::{self, Layout};
use std::cell::{Cell, UnsafeCell};
use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::slice;

/// Initial chunk size for a fresh `BumpArena` (64 KiB).
const MIN_CHUNK_BYTES: usize = 64 * 1024;
/// Hard ceiling on normal bump chunk growth (4 MiB).
///
/// Prevents exponential chunk doubling (`64 MB -> 128 MB -> 256 MB`) across parallel worker
/// arenas, slashing unused tail slack, peak RSS, and Linux `mmap_lock`/zero-page-fault `sys` time.
const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Alignment used for bump chunk allocations (supports 16-byte SIMD/u128 types without extra padding).
const CHUNK_ALIGN: usize = 16;

/// Stable pointer to a single value allocated inside a `BumpArena`.
///
/// Valid for the lifetime of the `BumpArena` that created it.
pub struct ArenaBox<T> {
    ptr: NonNull<T>,
    _marker: PhantomData<T>,
}

impl<T> fmt::Debug for ArenaBox<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ArenaBox({:p})", self.ptr)
    }
}

impl<T> Clone for ArenaBox<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ArenaBox<T> {}

impl<T> ArenaBox<T> {
    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.ptr.as_ptr()
    }
}

/// Stable pointer + length to a contiguous slice allocated inside a `BumpArena`.
///
/// Valid for the lifetime of the `BumpArena` that created it.
pub struct ArenaSlice<T> {
    ptr: NonNull<T>,
    len: u32,
    _marker: PhantomData<T>,
}

impl<T> fmt::Debug for ArenaSlice<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ArenaSlice({:p}, len={})", self.ptr, self.len)
    }
}

impl<T> Clone for ArenaSlice<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ArenaSlice<T> {}

// SAFETY: `ArenaSlice<T>` is an immutable handle to bump-allocated elements that never move
// for the lifetime of the owning `BumpArena`, just like `&[T]`.
unsafe impl<T: Sync> Send for ArenaSlice<T> {}
unsafe impl<T: Sync> Sync for ArenaSlice<T> {}

impl<T> ArenaSlice<T> {
    #[inline]
    pub fn empty() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn into_raw_parts(self) -> (NonNull<T>, u32) {
        (self.ptr, self.len)
    }

    /// Reconstruct an `ArenaSlice` from raw parts previously obtained via `into_raw_parts`.
    ///
    /// # Safety
    /// `ptr` and `len` must have come from a live `ArenaSlice<T>` allocated in the same arena.
    #[inline]
    pub unsafe fn from_raw_parts(ptr: NonNull<T>, len: u32) -> Self {
        Self {
            ptr,
            len,
            _marker: PhantomData,
        }
    }

    /// Return a zero-copy suffix subslice starting at `start` (`O(1)`, zero allocation).
    /// Returns `None` if `start > self.len`.
    #[inline]
    pub fn slice_from(self, start: u32) -> Option<Self> {
        if start > self.len {
            return None;
        }
        let rem = self.len - start;
        if rem == 0 {
            return Some(Self::empty());
        }
        // SAFETY: `self.len > 0` and `start < self.len`, so `self.ptr` points to a valid
        // contiguous arena allocation of `self.len` elements and `ptr.add(start)` is in-bounds.
        let ptr = unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(start as usize)) };
        Some(Self {
            ptr,
            len: rem,
            _marker: PhantomData,
        })
    }
}

/// Region/bump allocator backing evaluation values, slices, and thunks.
///
/// All allocations have stable addresses for the lifetime of the `BumpArena`
/// and are freed in bulk when the arena is dropped. Because `BumpArena`
/// does not run destructors on individual allocations, callers should only
/// allocate types whose drop is a no-op (`!needs_drop::<T>()`).
///
/// Chunks grow from 64 KiB up to a hard cap of `MAX_CHUNK_BYTES` (4 MiB) so
/// parallel worker arenas never over-allocate 64–256 MiB slabs.
pub struct BumpArena {
    cur: Cell<usize>,
    end: Cell<usize>,
    next_chunk_bytes: Cell<usize>,
    allocated: Cell<usize>,
    chunks: UnsafeCell<Vec<(*mut u8, Layout)>>,
}

// SAFETY: `BumpArena` owns all allocated heap chunks exclusively and is `!Sync`
// (via `Cell`/`UnsafeCell`), so moving it across threads transfers sole ownership.
unsafe impl Send for BumpArena {}

impl Drop for BumpArena {
    fn drop(&mut self) {
        let chunks = self.chunks.get_mut();
        for &(ptr, layout) in chunks.iter() {
            // SAFETY: every `(ptr, layout)` was allocated via `alloc::alloc(layout)`.
            unsafe { alloc::dealloc(ptr, layout) };
        }
    }
}

impl Default for BumpArena {
    fn default() -> Self {
        Self::new()
    }
}

impl BumpArena {
    pub fn new() -> Self {
        Self {
            cur: Cell::new(0),
            end: Cell::new(0),
            next_chunk_bytes: Cell::new(MIN_CHUNK_BYTES),
            allocated: Cell::new(0),
            chunks: UnsafeCell::new(Vec::new()),
        }
    }

    pub fn with_capacity(bytes: usize) -> Self {
        let initial = bytes.clamp(4096, MAX_CHUNK_BYTES);
        let arena = Self {
            cur: Cell::new(0),
            end: Cell::new(0),
            next_chunk_bytes: Cell::new(initial),
            allocated: Cell::new(0),
            chunks: UnsafeCell::new(Vec::new()),
        };
        if bytes > 0 {
            let chunk_size = bytes.max(4096);
            arena.alloc_new_active_chunk(chunk_size, CHUNK_ALIGN);
        }
        arena
    }

    #[cold]
    #[inline(never)]
    fn alloc_new_active_chunk(&self, size: usize, align: usize) -> *mut u8 {
        let layout =
            Layout::from_size_align(size, align.max(CHUNK_ALIGN)).expect("valid chunk layout");
        // SAFETY: `size > 0` and `align` is a power of two.
        let ptr = unsafe { alloc::alloc(layout) };
        if ptr.is_null() {
            alloc::handle_alloc_error(layout);
        }
        // SAFETY: `BumpArena` is `!Sync`, so no concurrent mutable access to `self.chunks`.
        unsafe { (*self.chunks.get()).push((ptr, layout)) };
        self.allocated.set(self.allocated.get() + size);
        let base = ptr as usize;
        self.cur.set(base);
        self.end.set(base + size);
        ptr
    }

    #[cold]
    #[inline(never)]
    fn alloc_slow(&self, layout: Layout) -> NonNull<u8> {
        let size = layout.size();
        let align = layout.align().max(CHUNK_ALIGN);
        // Oversized single allocation: allocate a dedicated exact-sized chunk without
        // throwing away the remaining capacity of the current active chunk.
        if size > MAX_CHUNK_BYTES / 2 {
            let exact_layout =
                Layout::from_size_align(size, align).expect("valid oversized layout");
            // SAFETY: `size > 0` and `align` is a power of two.
            let ptr = unsafe { alloc::alloc(exact_layout) };
            if ptr.is_null() {
                alloc::handle_alloc_error(exact_layout);
            }
            // SAFETY: `BumpArena` is `!Sync`, exclusive access to `chunks`.
            unsafe { (*self.chunks.get()).push((ptr, exact_layout)) };
            self.allocated.set(self.allocated.get() + size);
            // SAFETY: checked non-null above.
            return unsafe { NonNull::new_unchecked(ptr) };
        }

        let want = self.next_chunk_bytes.get().max(size).min(MAX_CHUNK_BYTES);
        self.next_chunk_bytes
            .set(want.saturating_mul(2).min(MAX_CHUNK_BYTES));
        let ptr = self.alloc_new_active_chunk(want, align);
        self.cur.set(ptr as usize + size);
        // SAFETY: `alloc_new_active_chunk` panics/aborts on null and aligns to `>= layout.align()`.
        unsafe { NonNull::new_unchecked(ptr) }
    }

    #[inline(always)]
    fn alloc_layout(&self, layout: Layout) -> NonNull<u8> {
        let size = layout.size();
        if size == 0 {
            // SAFETY: `layout.align()` is always non-zero.
            return unsafe { NonNull::new_unchecked(layout.align() as *mut u8) };
        }
        let align_mask = layout.align() - 1;
        let cur = self.cur.get();
        let aligned = cur.wrapping_add(align_mask) & !align_mask;
        if let Some(next) = aligned.checked_add(size)
            && next <= self.end.get()
        {
            self.cur.set(next);
            // SAFETY: `aligned >= cur > 0` (since `self.end.get() == 0` initially forces slow path)
            // and `[aligned, next)` lies inside the active allocated chunk.
            return unsafe { NonNull::new_unchecked(aligned as *mut u8) };
        }
        self.alloc_slow(layout)
    }

    /// Allocate a single trivially-droppable value in the arena.
    #[inline]
    pub fn alloc<T>(&self, val: T) -> ArenaBox<T> {
        debug_assert!(
            !std::mem::needs_drop::<T>(),
            "BumpArena::alloc requires types that do not need Drop"
        );
        let ptr = self.alloc_layout(Layout::new::<T>()).cast::<T>();
        // SAFETY: `ptr` is valid, properly aligned for `T`, and unaliased.
        unsafe { ptr.as_ptr().write(val) };
        ArenaBox {
            ptr,
            _marker: PhantomData,
        }
    }

    /// Copy a slice into the arena and return its stable `ArenaSlice`.
    #[inline]
    pub fn alloc_slice_copy<T: Copy>(&self, src: &[T]) -> ArenaSlice<T> {
        if src.is_empty() {
            return ArenaSlice::empty();
        }
        let len = u32::try_from(src.len()).expect("slice length exceeds u32::MAX");
        let layout = Layout::array::<T>(src.len()).expect("slice layout overflow");
        let ptr = self.alloc_layout(layout).cast::<T>();
        // SAFETY: `ptr` is freshly allocated and valid for `src.len()` elements of `T`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len()) };
        ArenaSlice {
            ptr,
            len,
            _marker: PhantomData,
        }
    }

    /// Copy a slice into the arena, mutate the newly allocated copy in place via `f`,
    /// and return its stable `ArenaSlice` (eliminates double-copying through scratch buffers).
    #[inline]
    pub fn alloc_slice_copy_with<T: Copy>(
        &self,
        src: &[T],
        f: impl FnOnce(&mut [T]),
    ) -> ArenaSlice<T> {
        if src.is_empty() {
            return ArenaSlice::empty();
        }
        let len = u32::try_from(src.len()).expect("slice length exceeds u32::MAX");
        let layout = Layout::array::<T>(src.len()).expect("slice layout overflow");
        let ptr = self.alloc_layout(layout).cast::<T>();
        // SAFETY: `ptr` is freshly allocated and valid for `src.len()` elements of `T`.
        let dst = unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
            slice::from_raw_parts_mut(ptr.as_ptr(), src.len())
        };
        f(dst);
        ArenaSlice {
            ptr,
            len,
            _marker: PhantomData,
        }
    }

    /// Allocate a slice of `len` elements filled with `fill`, populate it via `f`,
    /// and return its stable `ArenaSlice`.
    #[inline]
    pub fn alloc_slice_fill_with<T: Copy>(
        &self,
        len: usize,
        fill: T,
        f: impl FnOnce(&mut [T]),
    ) -> ArenaSlice<T> {
        if len == 0 {
            return ArenaSlice::empty();
        }
        let len_u32 = u32::try_from(len).expect("slice length exceeds u32::MAX");
        let layout = Layout::array::<T>(len).expect("slice layout overflow");
        let ptr = self.alloc_layout(layout).cast::<T>();
        // SAFETY: `ptr` is freshly allocated for `len` elements; we initialize every slot before
        // forming `&mut [T]`.
        let dst = unsafe {
            for i in 0..len {
                ptr.as_ptr().add(i).write(fill);
            }
            slice::from_raw_parts_mut(ptr.as_ptr(), len)
        };
        f(dst);
        ArenaSlice {
            ptr,
            len: len_u32,
            _marker: PhantomData,
        }
    }

    /// Allocate a single contiguous slice concatenating `a` and `b` directly in the arena
    /// (single copy, zero intermediate scratch buffer).
    #[inline]
    pub fn alloc_slice_concat<T: Copy>(&self, a: &[T], b: &[T]) -> ArenaSlice<T> {
        let total = a.len().checked_add(b.len()).expect("slice concat overflow");
        if total == 0 {
            return ArenaSlice::empty();
        }
        let len = u32::try_from(total).expect("slice length exceeds u32::MAX");
        let layout = Layout::array::<T>(total).expect("slice layout overflow");
        let ptr = self.alloc_layout(layout).cast::<T>();
        // SAFETY: `ptr` is valid and properly aligned for `total == a.len() + b.len()` elements of `T`,
        // and does not overlap `a` or `b` because it was freshly allocated from `self`.
        unsafe {
            std::ptr::copy_nonoverlapping(a.as_ptr(), ptr.as_ptr(), a.len());
            std::ptr::copy_nonoverlapping(b.as_ptr(), ptr.as_ptr().add(a.len()), b.len());
        }
        ArenaSlice {
            ptr,
            len,
            _marker: PhantomData,
        }
    }

    /// Allocate an uninitialized slice of `len` `Copy` elements and let `f` initialize all `len`
    /// elements in place before returning the `ArenaSlice`.
    ///
    /// # Safety
    /// `f` must initialize all `len` elements at the provided pointer before returning.
    #[inline]
    pub unsafe fn alloc_slice_uninit_with<T: Copy>(
        &self,
        len: usize,
        f: impl FnOnce(*mut T),
    ) -> ArenaSlice<T> {
        if len == 0 {
            return ArenaSlice::empty();
        }
        let len_u32 = u32::try_from(len).expect("slice length exceeds u32::MAX");
        let layout = Layout::array::<T>(len).expect("slice layout overflow");
        let ptr = self.alloc_layout(layout).cast::<T>();
        f(ptr.as_ptr());
        ArenaSlice {
            ptr,
            len: len_u32,
            _marker: PhantomData,
        }
    }

    /// Copy a string slice into the arena and return its UTF-8 byte `ArenaSlice`.
    #[inline]
    pub fn alloc_str(&self, s: &str) -> ArenaSlice<u8> {
        self.alloc_slice_copy(s.as_bytes())
    }

    /// Dereference an `ArenaBox` allocated from **this** arena.
    ///
    /// # Safety
    /// `handle` must have been allocated from `self`.
    #[inline]
    pub unsafe fn get<T>(&self, handle: ArenaBox<T>) -> &T {
        // SAFETY: Caller guarantees `handle` came from `self`, and `BumpArena`
        // keeps all allocations live and immovable until `self` is dropped.
        unsafe { handle.ptr.as_ref() }
    }

    /// Dereference an `ArenaSlice` allocated from **this** arena.
    ///
    /// # Safety
    /// `handle` must have been allocated from `self` (or be `ArenaSlice::empty()`).
    #[inline]
    pub unsafe fn get_slice<T>(&self, handle: ArenaSlice<T>) -> &[T] {
        if handle.len == 0 {
            return &[];
        }
        // SAFETY: Caller guarantees `handle` came from `self`, `ptr` is valid
        // for `len` initialized elements, and `BumpArena` never moves allocations.
        unsafe { slice::from_raw_parts(handle.ptr.as_ptr(), handle.len as usize) }
    }

    /// Dereference a UTF-8 string slice allocated via `alloc_str` from **this** arena.
    ///
    /// # Safety
    /// `handle` must have been allocated from `self` via `alloc_str` (or be empty).
    #[inline]
    pub unsafe fn get_str(&self, handle: ArenaSlice<u8>) -> &str {
        // SAFETY: Bytes originated from a valid `&str` in `alloc_str`.
        unsafe { std::str::from_utf8_unchecked(self.get_slice(handle)) }
    }

    /// Total bytes allocated by the underlying bump chunks.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.allocated.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bump_alloc_and_slice() {
        let arena = BumpArena::new();
        let boxed = arena.alloc(42u64);
        let slice = arena.alloc_slice_copy(&[1u32, 2, 3, 4]);
        let empty: ArenaSlice<u32> = arena.alloc_slice_copy(&[]);
        let text = arena.alloc_str("/nix/store/abc-hello");

        // Allocate more to force potential chunk growth; old handles must stay valid.
        for i in 0..10_000u64 {
            let _ = arena.alloc(i);
        }

        unsafe {
            assert_eq!(*arena.get(boxed), 42);
            assert_eq!(arena.get_slice(slice), &[1, 2, 3, 4]);
            assert_eq!(arena.get_slice(empty), &[]);
            assert_eq!(arena.get_str(text), "/nix/store/abc-hello");
        }
        assert!(arena.allocated_bytes() > 0);
    }

    #[test]
    fn bump_arena_caps_chunk_growth_and_handles_oversized_alloc() {
        let arena = BumpArena::new();
        // Allocate ~10 MiB in 1 KiB slices: chunks cap at 4 MiB (never 16/32/64 MiB slabs).
        let buf = [7u8; 1024];
        let mut handles = Vec::with_capacity(10_240);
        for _ in 0..10_240 {
            handles.push(arena.alloc_slice_copy(&buf));
        }
        // Oversized single allocation (> MAX_CHUNK_BYTES / 2) uses exact-sized chunk.
        let big = arena.alloc_slice_fill_with(3 * 1024 * 1024, 42u8, |s| {
            s[0] = 1;
            s[s.len() - 1] = 99;
        });
        unsafe {
            assert_eq!(arena.get_slice(handles[0])[0], 7);
            assert_eq!(arena.get_slice(handles[10_239])[1023], 7);
            let big_s = arena.get_slice(big);
            assert_eq!(big_s[0], 1);
            assert_eq!(big_s[big_s.len() - 1], 99);
        }
        // Total allocated should be close to ~13-17 MiB (nowhere near 32+ MiB doubling).
        assert!(
            arena.allocated_bytes() <= 20 * 1024 * 1024,
            "allocated too much slack: {} bytes",
            arena.allocated_bytes()
        );
    }
}
