use std::fmt;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::slice;

use bumpalo::Bump;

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
/// and are freed in bulk when the arena is dropped. Because `bumpalo::Bump`
/// does not run destructors on individual allocations, callers should only
/// allocate types whose drop is a no-op (`!needs_drop::<T>()`).
pub struct BumpArena {
    bump: Bump,
}

impl Default for BumpArena {
    fn default() -> Self {
        Self::new()
    }
}

impl BumpArena {
    pub fn new() -> Self {
        Self { bump: Bump::new() }
    }

    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            bump: Bump::with_capacity(bytes),
        }
    }

    /// Allocate a single trivially-droppable value in the arena.
    #[inline]
    pub fn alloc<T>(&self, val: T) -> ArenaBox<T> {
        debug_assert!(
            !std::mem::needs_drop::<T>(),
            "BumpArena::alloc requires types that do not need Drop"
        );
        let r: &mut T = self.bump.alloc(val);
        ArenaBox {
            ptr: NonNull::from(r),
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
        let dst: &mut [T] = self.bump.alloc_slice_copy(src);
        ArenaSlice {
            ptr: NonNull::new(dst.as_mut_ptr()).expect("non-empty bump slice is non-null"),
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
        let dst: &mut [T] = self.bump.alloc_slice_copy(src);
        f(dst);
        ArenaSlice {
            ptr: NonNull::new(dst.as_mut_ptr()).expect("non-empty bump slice is non-null"),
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
        let dst: &mut [T] = self.bump.alloc_slice_fill_copy(len, fill);
        f(dst);
        ArenaSlice {
            ptr: NonNull::new(dst.as_mut_ptr()).expect("non-empty bump slice is non-null"),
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
        let layout = std::alloc::Layout::array::<T>(total).expect("slice layout overflow");
        let ptr = self.bump.alloc_layout(layout).cast::<T>();
        // SAFETY: `ptr` is valid and properly aligned for `total == a.len() + b.len()` elements of `T`,
        // and does not overlap `a` or `b` because it was freshly allocated from `self.bump`.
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
        let layout = std::alloc::Layout::array::<T>(len).expect("slice layout overflow");
        let ptr = self.bump.alloc_layout(layout).cast::<T>();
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
        // SAFETY: Caller guarantees `handle` came from `self`, and `Bump`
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
        // for `len` initialized elements, and `Bump` never moves allocations.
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
        self.bump.allocated_bytes()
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
}
