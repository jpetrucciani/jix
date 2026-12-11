//! Pure-Rust, zero-unsafe, zero-extra-dependency RFC 8032 Ed25519 signing for Nix `.narinfo`
//! binary cache signatures.
//!
//! Built directly on `sha2::Sha512` (already in the workspace dependency graph) so `jix push
//! --secret-key-file` signs `.narinfo` artifacts natively without spawning `nix store sign`.
//!
//! Arithmetic uses constant-time radix-2^51 field elements modulo `p = 2^255 - 19`, complete
//! unified extended twisted Edwards point addition (RFC 8032 §5.1.4), and constant-time
//! 512-bit modular reduction modulo the prime group order `L`.

use sha2::{Digest, Sha512};

const MASK_51: u64 = (1u64 << 51) - 1;

/// `2 * p` in radix-2^51 limbs (`p = 2^255 - 19`), used for branchless underflow-free subtraction.
const TWO_P: [u64; 5] = [
    0x000f_ffff_ffff_ffda,
    0x000f_ffff_ffff_fffe,
    0x000f_ffff_ffff_fffe,
    0x000f_ffff_ffff_fffe,
    0x000f_ffff_ffff_fffe,
];

/// `2 * d mod p`, where `d = -121665 / 121666 mod p`.
const D2: Fe = Fe([
    0x0006_9b94_26b2_f159,
    0x0003_5050_762a_dd7a,
    0x0003_cf44_c003_8052,
    0x0006_738c_c740_7977,
    0x0002_406d_9dc5_6dff,
]);

/// `d = -121665 / 121666 mod p` in little-endian canonical bytes (RFC 8032 §5.1).
const D_BYTES: [u8; 32] = [
    0xa3, 0x78, 0x59, 0x13, 0xca, 0x4d, 0xeb, 0x75, 0xab, 0xd8, 0x41, 0x41, 0x4d, 0x0a, 0x70, 0x00,
    0x98, 0xe8, 0x79, 0x77, 0x79, 0x40, 0xc7, 0x8c, 0x73, 0xfe, 0x6f, 0x2b, 0xee, 0x6c, 0x03, 0x52,
];

/// `sqrt(-1) = 2^((p - 1) / 4) mod p` in little-endian canonical bytes (RFC 8032 §5.1.3).
const SQRT_M1_BYTES: [u8; 32] = [
    0xb0, 0xa0, 0x0e, 0x4a, 0x27, 0x1b, 0xee, 0xc4, 0x78, 0xe4, 0x2f, 0xad, 0x06, 0x18, 0x43, 0x2f,
    0xa7, 0xd7, 0xfb, 0x3d, 0x99, 0x00, 0x4d, 0x2b, 0x0b, 0xdf, 0xc1, 0x4f, 0x80, 0x24, 0x83, 0x2b,
];

/// Ed25519 base point `B = (Bx, By, 1, Bx * By mod p)`.
const BASE_X: Fe = Fe([
    0x0006_2d60_8f25_d51a,
    0x0004_12a4_b4f6_592a,
    0x0007_5b71_71a4_b31d,
    0x0001_ff60_5271_18fe,
    0x0002_1693_6d3c_d6e5,
]);

const BASE_Y: Fe = Fe([
    0x0006_6666_6666_6658,
    0x0004_cccc_cccc_cccc,
    0x0001_9999_9999_9999,
    0x0003_3333_3333_3333,
    0x0006_6666_6666_6666,
]);

const BASE_T: Fe = Fe([
    0x0006_8ab3_a5b7_dda3,
    0x0000_0eea_2a5e_adbb,
    0x0002_af8d_f483_c27e,
    0x0003_32b3_7527_4732,
    0x0006_7875_f0fd_78b7,
]);

/// Group order `L = 2^252 + 27742317777372353535851937790883648493` in little-endian `u64` words.
const L_U64: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

/// Field element in `GF(2^255 - 19)`, represented in 5 little-endian radix-2^51 limbs.
///
/// Invariant: after every operation, each limb is strictly less than `2^51`.
#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    #[inline]
    fn reduce_limbs(mut h: [u64; 5]) -> Self {
        let mut c = h[0] >> 51;
        h[0] &= MASK_51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK_51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK_51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK_51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK_51;

        h[0] += c * 19;
        c = h[0] >> 51;
        h[0] &= MASK_51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK_51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK_51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK_51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK_51;
        h[0] += c * 19;

        Self(h)
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::reduce_limbs([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::reduce_limbs([
            self.0[0] + TWO_P[0] - rhs.0[0],
            self.0[1] + TWO_P[1] - rhs.0[1],
            self.0[2] + TWO_P[2] - rhs.0[2],
            self.0[3] + TWO_P[3] - rhs.0[3],
            self.0[4] + TWO_P[4] - rhs.0[4],
        ])
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a = self.0.map(u128::from);
        let b = rhs.0.map(u128::from);
        let b1_19 = b[1] * 19;
        let b2_19 = b[2] * 19;
        let b3_19 = b[3] * 19;
        let b4_19 = b[4] * 19;

        let mut t0 = a[0] * b[0] + a[1] * b4_19 + a[2] * b3_19 + a[3] * b2_19 + a[4] * b1_19;
        let mut t1 = a[0] * b[1] + a[1] * b[0] + a[2] * b4_19 + a[3] * b3_19 + a[4] * b2_19;
        let mut t2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[3] * b4_19 + a[4] * b3_19;
        let mut t3 = a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0] + a[4] * b4_19;
        let mut t4 = a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0];

        let mask = u128::from(MASK_51);
        t1 += t0 >> 51;
        t0 &= mask;
        t2 += t1 >> 51;
        t1 &= mask;
        t3 += t2 >> 51;
        t2 &= mask;
        t4 += t3 >> 51;
        t3 &= mask;
        t0 += (t4 >> 51) * 19;
        t4 &= mask;
        t1 += t0 >> 51;
        t0 &= mask;

        Self::reduce_limbs([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    #[inline]
    fn square(self) -> Self {
        self.mul(self)
    }

    fn pow2k(self, k: u32) -> Self {
        let mut out = self;
        for _ in 0..k {
            out = out.square();
        }
        out
    }

    /// Multiplicative inverse modulo `p = 2^255 - 19` via Fermat's Little Theorem:
    /// `self^(p - 2) = self^(2^255 - 21)`.
    fn invert(self) -> Self {
        let t0 = self.square();
        let t1 = t0.square().square();
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2);
        let t4 = t3.square();
        let t5 = t2.mul(t4);
        let t6 = t5.pow2k(5);
        let t7 = t6.mul(t5);
        let t8 = t7.pow2k(10);
        let t9 = t8.mul(t7);
        let t10 = t9.pow2k(20);
        let t11 = t10.mul(t9);
        let t12 = t11.pow2k(10);
        let t13 = t12.mul(t7);
        let t14 = t13.pow2k(50);
        let t15 = t14.mul(t13);
        let t16 = t15.pow2k(100);
        let t17 = t16.mul(t15);
        let t18 = t17.pow2k(50);
        let t19 = t18.mul(t13);
        let t20 = t19.pow2k(5);
        t20.mul(t3)
    }

    /// Compute `self^((p - 5) / 8) = self^(2^252 - 3) mod p` for RFC 8032 §5.1.3 square-root
    /// decompression.
    fn pow_p58(self) -> Self {
        let t0 = self.square();
        let t1 = t0.square().square();
        let t2 = self.mul(t1);
        let t3 = t0.mul(t2);
        let t4 = t3.square();
        let t5 = t2.mul(t4); // self^(2^5 - 1)
        let t6 = t5.pow2k(5);
        let t7 = t6.mul(t5); // self^(2^10 - 1)
        let t8 = t7.pow2k(10);
        let t9 = t8.mul(t7); // self^(2^20 - 1)
        let t10 = t9.pow2k(20);
        let t11 = t10.mul(t9); // self^(2^40 - 1)
        let t12 = t11.pow2k(10);
        let t13 = t12.mul(t7); // self^(2^50 - 1)
        let t14 = t13.pow2k(50);
        let t15 = t14.mul(t13); // self^(2^100 - 1)
        let t16 = t15.pow2k(100);
        let t17 = t16.mul(t15); // self^(2^200 - 1)
        let t18 = t17.pow2k(50);
        let t19 = t18.mul(t13); // self^(2^250 - 1)
        t19.pow2k(2).mul(self) // self^(2^252 - 3)
    }

    /// Unpack a 255-bit little-endian integer (with bit 255 already cleared) into radix-2^51 limbs.
    fn from_bytes_unchecked(b: &[u8; 32]) -> Self {
        let w = bytes32_to_u64x4(b);
        Self([
            w[0] & MASK_51,
            ((w[0] >> 51) | (w[1] << 13)) & MASK_51,
            ((w[1] >> 38) | (w[2] << 26)) & MASK_51,
            ((w[2] >> 25) | (w[3] << 39)) & MASK_51,
            (w[3] >> 12) & MASK_51,
        ])
    }

    /// Parse a canonical little-endian field element strictly `< p = 2^255 - 19` (bit 255 must be 0).
    fn from_bytes_strict(b: &[u8; 32]) -> Option<Self> {
        if (b[31] & 0x80) != 0 {
            return None;
        }
        // Check b < 2^255 - 19: `b >= p` iff b[31] == 0x7f, b[1..31] are all 0xff, and b[0] >= 0xed.
        let all_high_ff = b[31] == 0x7f && b[1..31].iter().all(|&x| x == 0xff);
        if all_high_ff && b[0] >= 0xed {
            return None;
        }
        Some(Self::from_bytes_unchecked(b))
    }

    #[inline]
    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    /// Constant-time select: returns `a` if `choice == 0`, `b` if `choice == 1`.
    #[inline]
    fn ct_select(a: Self, b: Self, choice: u8) -> Self {
        let mask = 0u64.wrapping_sub(u64::from(choice & 1));
        Self([
            a.0[0] ^ (mask & (a.0[0] ^ b.0[0])),
            a.0[1] ^ (mask & (a.0[1] ^ b.0[1])),
            a.0[2] ^ (mask & (a.0[2] ^ b.0[2])),
            a.0[3] ^ (mask & (a.0[3] ^ b.0[3])),
            a.0[4] ^ (mask & (a.0[4] ^ b.0[4])),
        ])
    }

    /// Canonical little-endian 32-byte encoding in `[0, p - 1]`.
    fn to_bytes(self) -> [u8; 32] {
        let mut h = Self::reduce_limbs(self.0).0;

        // Constant-time check: q == 1 iff value >= 2^255 - 19 = p.
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        // Adding 19*q and dropping bit 255 subtracts p when q == 1 and leaves h unchanged when q == 0.
        h[0] += 19 * q;
        let mut c = h[0] >> 51;
        h[0] &= MASK_51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK_51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK_51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK_51;
        h[4] += c;
        h[4] &= MASK_51;

        // Pack five 51-bit limbs into four 64-bit little-endian words (255 bits total).
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }
}

/// Extended twisted Edwards curve point `(X : Y : Z : T)` where `x = X/Z`, `y = Y/Z`, `x*y = T/Z`.
#[derive(Clone, Copy, Debug)]
struct ExtendedPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtendedPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    const BASE: Self = Self {
        x: BASE_X,
        y: BASE_Y,
        z: Fe::ONE,
        t: BASE_T,
    };

    /// Complete unified point addition (RFC 8032 §5.1.4). Valid for all points including doubling
    /// and identity.
    fn add(&self, other: &Self) -> Self {
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(D2).mul(other.t);
        let d = self.z.add(self.z).mul(other.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);

        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    #[inline]
    fn ct_select(a: &Self, b: &Self, choice: u8) -> Self {
        Self {
            x: Fe::ct_select(a.x, b.x, choice),
            y: Fe::ct_select(a.y, b.y, choice),
            z: Fe::ct_select(a.z, b.z, choice),
            t: Fe::ct_select(a.t, b.t, choice),
        }
    }

    /// Constant-time scalar multiplication `scalar * self` (256-bit little-endian `scalar`).
    fn scalar_mul(&self, scalar: &[u8; 32]) -> Self {
        let mut acc = Self::IDENTITY;
        let mut base = *self;
        for &byte in scalar {
            for bit in 0..8 {
                let choice = (byte >> bit) & 1;
                let sum = acc.add(&base);
                acc = Self::ct_select(&acc, &sum, choice);
                base = base.add(&base);
            }
        }
        acc
    }

    /// Encode point per RFC 8032 §5.1.2: little-endian `y` with the sign bit of `x` in bit 255.
    fn encode(&self) -> [u8; 32] {
        let z_inv = self.z.invert();
        let x = self.x.mul(z_inv).to_bytes();
        let mut y = self.y.mul(z_inv).to_bytes();
        y[31] |= (x[0] & 1) << 7;
        y
    }

    /// Decode a 32-byte compressed Ed25519 point per RFC 8032 §5.1.3.
    fn decode(bytes: &[u8; 32]) -> Option<Self> {
        let sign = bytes[31] >> 7;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7f;
        let y = Fe::from_bytes_strict(&y_bytes)?;

        let d = Fe::from_bytes_unchecked(&D_BYTES);
        let sqrt_m1 = Fe::from_bytes_unchecked(&SQRT_M1_BYTES);

        let y2 = y.square();
        let u = y2.sub(Fe::ONE); // y^2 - 1
        let v = d.mul(y2).add(Fe::ONE); // d * y^2 + 1
        let v3 = v.square().mul(v);
        let v7 = v3.square().mul(v);

        let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());
        let vx2 = v.mul(x.square()).to_bytes();
        let u_bytes = u.to_bytes();
        let neg_u_bytes = u.neg().to_bytes();

        if ct_eq_32(&vx2, &u_bytes) {
            // Valid root as-is.
        } else if ct_eq_32(&vx2, &neg_u_bytes) {
            x = x.mul(sqrt_m1);
        } else {
            return None;
        }

        let x_bytes = x.to_bytes();
        if x_bytes == [0u8; 32] && sign == 1 {
            // RFC 8032 §5.1.3 rejects non-canonical negative zero.
            return None;
        }
        if (x_bytes[0] & 1) != sign {
            x = x.neg();
        }

        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }
}

/// Returns `true` iff the 256-bit little-endian integer `s` is strictly less than group order `L`.
fn scalar_lt_l(s: &[u8; 32]) -> bool {
    let w = bytes32_to_u64x4(s);
    for i in (0..4).rev() {
        if w[i] < L_U64[i] {
            return true;
        }
        if w[i] > L_U64[i] {
            return false;
        }
    }
    false
}

/// Verify an RFC 8032 §5.1.7 Ed25519 signature (`R || S`) over `message` against 32-byte `public_key`.
pub fn verify_ed25519(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let Some(a_point) = ExtendedPoint::decode(public_key) else {
        return false;
    };
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&signature[32..64]);

    if !scalar_lt_l(&s_bytes) {
        return false;
    }
    let Some(r_point) = ExtendedPoint::decode(&r_bytes) else {
        return false;
    };

    let k_hash = sha512_64(&[&r_bytes, public_key, message]);
    let k = reduce_512_mod_l(&bytes64_to_u64x8(&k_hash));

    let lhs = ExtendedPoint::BASE.scalar_mul(&s_bytes).encode();
    let rhs = r_point.add(&a_point.scalar_mul(&k)).encode();
    ct_eq_32(&lhs, &rhs)
}

/// Constant-time reduction of a 512-bit little-endian integer modulo `L`.
///
/// Invariant: at each step `rem < L < 2^253`, so `(rem << 1) | bit < 2*L < 2^254 < 2^256`
/// never overflows 4 `u64` words.
fn reduce_512_mod_l(words: &[u64; 8]) -> [u8; 32] {
    let mut rem = [0u64; 4];

    for word_idx in (0..8).rev() {
        let w = words[word_idx];
        for bit_idx in (0..64).rev() {
            let bit = (w >> bit_idx) & 1;

            // rem = (rem << 1) | bit
            let c0 = rem[0] >> 63;
            let c1 = rem[1] >> 63;
            let c2 = rem[2] >> 63;
            rem[0] = (rem[0] << 1) | bit;
            rem[1] = (rem[1] << 1) | c0;
            rem[2] = (rem[2] << 1) | c1;
            rem[3] = (rem[3] << 1) | c2;

            // diff = rem - L (with borrow)
            let mut diff = [0u64; 4];
            let mut borrow = 0u64;
            for i in 0..4 {
                let (d1, b1) = rem[i].overflowing_sub(L_U64[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                diff[i] = d2;
                borrow = u64::from(b1) + u64::from(b2);
            }

            // If borrow == 0 (rem >= L), replace rem with diff in constant time.
            let take_diff_mask = 0u64.wrapping_sub(1u64.wrapping_sub(borrow));
            for i in 0..4 {
                rem[i] ^= take_diff_mask & (rem[i] ^ diff[i]);
            }
        }
    }

    let mut out = [0u8; 32];
    for (i, &w) in rem.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn bytes64_to_u64x8(bytes: &[u8; 64]) -> [u64; 8] {
    let mut out = [0u64; 8];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
        *slot = u64::from_le_bytes(buf);
    }
    out
}

fn bytes32_to_u64x4(bytes: &[u8; 32]) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
        *slot = u64::from_le_bytes(buf);
    }
    out
}

/// Compute `(r + k * s) mod L`, where `k < L`, `r < L`, and `s < 2^255`.
///
/// Since `r + k * s < 2^253 + 2^253 * 2^255 < 2^509 < 2^512`, the unreduced sum always fits
/// inside 8 `u64` words with zero overflow.
fn scalar_mul_add_mod_l(k: &[u8; 32], s: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    let kw = bytes32_to_u64x4(k);
    let sw = bytes32_to_u64x4(s);
    let rw = bytes32_to_u64x4(r);

    let mut acc = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let prod = u128::from(kw[i]) * u128::from(sw[j]) + u128::from(acc[i + j]) + carry;
            acc[i + j] = prod as u64;
            carry = prod >> 64;
        }
        acc[i + 4] = carry as u64;
    }

    let mut carry = 0u128;
    for i in 0..4 {
        let sum = u128::from(acc[i]) + u128::from(rw[i]) + carry;
        acc[i] = sum as u64;
        carry = sum >> 64;
    }
    for slot in acc.iter_mut().skip(4) {
        let sum = u128::from(*slot) + carry;
        *slot = sum as u64;
        carry = sum >> 64;
    }

    reduce_512_mod_l(&acc)
}

fn sha512_64(slices: &[&[u8]]) -> [u8; 64] {
    let mut h = Sha512::new();
    for s in slices {
        h.update(s);
    }
    let digest = h.finalize();
    let mut out = [0u8; 64];
    out.copy_from_slice(&digest);
    out
}

/// Constant-time equality for 32-byte arrays.
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// RFC 8032 Ed25519 signing key derived from a 32-byte seed.
#[derive(Clone)]
pub struct SigningKey {
    scalar: [u8; 32],
    prefix: [u8; 32],
    public_key: [u8; 32],
}

impl std::fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SigningKey")
            .field("public_key", &base64_encode(&self.public_key))
            .finish_non_exhaustive()
    }
}

impl SigningKey {
    /// Expand a 32-byte Ed25519 seed per RFC 8032 §5.1.5.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let h = sha512_64(&[&seed]);

        let mut scalar = [0u8; 32];
        scalar.copy_from_slice(&h[..32]);
        scalar[0] &= 0xf8;
        scalar[31] = (scalar[31] & 0x3f) | 0x40;

        let mut prefix = [0u8; 32];
        prefix.copy_from_slice(&h[32..64]);

        let public_key = ExtendedPoint::BASE.scalar_mul(&scalar).encode();

        Self {
            scalar,
            prefix,
            public_key,
        }
    }

    /// Return the 32-byte compressed Ed25519 public key `A`.
    pub fn public_key_bytes(&self) -> [u8; 32] {
        self.public_key
    }

    /// Sign `message` per RFC 8032 §5.1.6 (pure Ed25519), returning the 64-byte signature `R || S`.
    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        let r_hash = sha512_64(&[&self.prefix, message]);
        let r = reduce_512_mod_l(&bytes64_to_u64x8(&r_hash));
        let r_point = ExtendedPoint::BASE.scalar_mul(&r).encode();

        let k_hash = sha512_64(&[&r_point, &self.public_key, message]);
        let k = reduce_512_mod_l(&bytes64_to_u64x8(&k_hash));
        let s = scalar_mul_add_mod_l(&k, &self.scalar, &r);

        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&r_point);
        sig[32..64].copy_from_slice(&s);
        sig
    }
}

/// Parsed Nix Ed25519 binary cache signing key (`<key-name>:<base64-secret>`).
#[derive(Clone, Debug)]
pub struct NixSigningKey {
    name: String,
    key: SigningKey,
}

impl NixSigningKey {
    /// Parse a Nix secret key file (`<key-name>:<base64(64-byte-seed||pub or 32-byte-seed)>`).
    pub fn parse(contents: &str) -> Result<Self, String> {
        let trimmed = contents.trim();
        let (name, b64_secret) = trimmed.split_once(':').ok_or_else(|| {
            "invalid Nix secret key format (expected '<key-name>:<base64-secret>')".to_owned()
        })?;
        let name = name.trim();
        let b64_secret = b64_secret.trim();
        if name.is_empty() || b64_secret.is_empty() {
            return Err(
                "invalid Nix secret key format (both key name and base64 secret must be non-empty)"
                    .to_owned(),
            );
        }
        if name.chars().any(char::is_whitespace) {
            return Err(format!(
                "invalid Nix secret key name '{name}' (must not contain whitespace)"
            ));
        }

        let raw = base64_decode(b64_secret)
            .map_err(|e| format!("invalid base64 in Nix secret key '{name}': {e}"))?;

        let key = match raw.len() {
            32 => {
                let mut seed = [0u8; 32];
                seed.copy_from_slice(&raw);
                SigningKey::from_seed(seed)
            }
            64 => {
                let mut seed = [0u8; 32];
                seed.copy_from_slice(&raw[..32]);
                let mut embedded_pub = [0u8; 32];
                embedded_pub.copy_from_slice(&raw[32..64]);
                let key = SigningKey::from_seed(seed);
                if !ct_eq_32(&key.public_key_bytes(), &embedded_pub) {
                    return Err(format!(
                        "corrupted Nix secret key '{name}': embedded public key does not match seed"
                    ));
                }
                key
            }
            other => {
                return Err(format!(
                    "invalid Nix secret key '{name}': expected 64-byte (seed||pub) or 32-byte (seed) Ed25519 key, got {other} bytes"
                ));
            }
        };

        Ok(Self {
            name: name.to_owned(),
            key,
        })
    }

    pub fn key_name(&self) -> &str {
        &self.name
    }

    /// Format the matching Nix public key string (`<key-name>:<base64(32-byte-pub)>`),
    /// identical to `nix key convert-secret-to-public`.
    #[allow(dead_code)]
    pub fn public_key_nix(&self) -> String {
        format!(
            "{}:{}",
            self.name,
            base64_encode(&self.key.public_key_bytes())
        )
    }

    /// Sign a canonical Nix `.narinfo` fingerprint (`1;<store_path>;sha256:<hash>;<size>;<refs>`)
    /// and return `<key-name>:<base64(64-byte-sig)>`.
    pub fn sign_fingerprint(&self, fingerprint: &str) -> String {
        let sig = self.key.sign(fingerprint.as_bytes());
        format!("{}:{}", self.name, base64_encode(&sig))
    }
}

/// Parsed Nix Ed25519 binary cache public key (`<key-name>:<base64(32-byte-pub)>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NixPublicKey {
    name: String,
    public_key: [u8; 32],
}

impl NixPublicKey {
    /// Parse a Nix public key entry such as `cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY=`.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        let (name, b64) = trimmed.split_once(':').ok_or_else(|| {
            format!("invalid Nix public key '{trimmed}' (expected '<key-name>:<base64-pub>')")
        })?;
        let name = name.trim();
        let b64 = b64.trim();
        if name.is_empty() || b64.is_empty() {
            return Err(format!("invalid Nix public key '{trimmed}'"));
        }
        let raw = base64_decode(b64)
            .map_err(|e| format!("invalid base64 in Nix public key '{name}': {e}"))?;
        if raw.len() != 32 {
            return Err(format!(
                "invalid Nix public key '{name}': expected 32 bytes, got {}",
                raw.len()
            ));
        }
        let mut public_key = [0u8; 32];
        public_key.copy_from_slice(&raw);
        Ok(Self {
            name: name.to_owned(),
            public_key,
        })
    }

    pub fn key_name(&self) -> &str {
        &self.name
    }

    /// Verify a Nix signature `<key-name>:<base64(64-byte-sig)>` over `fingerprint`.
    pub fn verify_fingerprint(&self, fingerprint: &str, sig_nix: &str) -> bool {
        let Some((sig_name, sig_b64)) = sig_nix.trim().split_once(':') else {
            return false;
        };
        if sig_name != self.name {
            return false;
        }
        let Ok(raw) = base64_decode(sig_b64.trim()) else {
            return false;
        };
        if raw.len() != 64 {
            return false;
        }
        let mut sig = [0u8; 64];
        sig.copy_from_slice(&raw);
        verify_ed25519(&self.public_key, fingerprint.as_bytes(), &sig)
    }
}

// ============================================================================
// Pure-Rust RFC 4648 Standard Base64
// ============================================================================

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode raw bytes as standard RFC 4648 Base64 with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_ALPHABET[(n & 0x3f) as usize] as char);
    }
    match remainder {
        [b0] => {
            let n = u32::from(*b0) << 16;
            out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        [b0, b1] => {
            let n = (u32::from(*b0) << 16) | (u32::from(*b1) << 8);
            out.push(B64_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
            out.push(B64_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Decode standard RFC 4648 Base64 (requiring valid 4-byte quantum padding).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "base64 length {} is not a multiple of 4",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let (chunks, _) = bytes.as_chunks::<4>();
    let num_chunks = chunks.len();

    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == num_chunks;
        let v0 = b64_val(chunk[0])
            .ok_or_else(|| format!("invalid base64 character {:?}", chunk[0] as char))?;
        let v1 = b64_val(chunk[1])
            .ok_or_else(|| format!("invalid base64 character {:?}", chunk[1] as char))?;

        match (chunk[2], chunk[3]) {
            (b'=', b'=') => {
                if !is_last {
                    return Err("unexpected '=' padding before end of base64 input".to_owned());
                }
                if (v1 & 0x0f) != 0 {
                    return Err("non-zero trailing bits in padded base64 quantum".to_owned());
                }
                out.push((v0 << 2) | (v1 >> 4));
            }
            (c2, b'=') => {
                if !is_last {
                    return Err("unexpected '=' padding before end of base64 input".to_owned());
                }
                let v2 = b64_val(c2)
                    .ok_or_else(|| format!("invalid base64 character {:?}", c2 as char))?;
                if (v2 & 0x03) != 0 {
                    return Err("non-zero trailing bits in padded base64 quantum".to_owned());
                }
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
            }
            (b'=', _) => {
                return Err("malformed base64 padding".to_owned());
            }
            (c2, c3) => {
                let v2 = b64_val(c2)
                    .ok_or_else(|| format!("invalid base64 character {:?}", c2 as char))?;
                let v3 = b64_val(c3)
                    .ok_or_else(|| format!("invalid base64 character {:?}", c3 as char))?;
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
                out.push((v2 << 6) | v3);
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_bytes(hex: &str) -> Vec<u8> {
        assert!(hex.len().is_multiple_of(2));
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn bytes_to_hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn hex_to_32(hex: &str) -> [u8; 32] {
        let v = hex_to_bytes(hex);
        assert_eq!(v.len(), 32);
        let mut out = [0u8; 32];
        out.copy_from_slice(&v);
        out
    }

    #[test]
    fn rfc8032_test_vector_1_empty_message() {
        let seed = hex_to_32("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
        let key = SigningKey::from_seed(seed);
        assert_eq!(
            bytes_to_hex(&key.public_key_bytes()),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig = key.sign(b"");
        assert_eq!(
            bytes_to_hex(&sig),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
    }

    #[test]
    fn rfc8032_test_vector_2_one_byte_message() {
        let seed = hex_to_32("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
        let key = SigningKey::from_seed(seed);
        assert_eq!(
            bytes_to_hex(&key.public_key_bytes()),
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
        );
        let sig = key.sign(&[0x72]);
        assert_eq!(
            bytes_to_hex(&sig),
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        );
    }

    #[test]
    fn rfc8032_test_vector_3_two_byte_message() {
        let seed = hex_to_32("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7");
        let key = SigningKey::from_seed(seed);
        assert_eq!(
            bytes_to_hex(&key.public_key_bytes()),
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025"
        );
        let sig = key.sign(&[0xaf, 0x82]);
        assert_eq!(
            bytes_to_hex(&sig),
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac\
             18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        );
    }

    #[test]
    fn upstream_nix_key_and_narinfo_signature_parity() {
        // Ground-truth vector generated by upstream `nix 2.34.9`:
        //   nix key generate-secret --key-name jix-test-1
        //   nix key convert-secret-to-public
        //   nix store sign --key-file ... <store-path-for-hello.txt>
        let sec_str = "jix-test-1:Ze29c9euOQEeGSMAcpVVEkLr7NcHQZmXNTDNwV5ZtoqNpA/PdMBDA7bdPyPZz2iz+65moXjYdjrenduHnjEiiA==\n";
        let expected_pub = "jix-test-1:jaQPz3TAQwO23T8j2c9os/uuZqF42HY63p3bh54xIog=";
        // Split `/nix/store/` from the hash so FOD source fetchers (`fetchFromGitHub`) never
        // mistake this ground-truth test vector for a live store-path reference.
        let fingerprint = concat!(
            "1;/nix/store/",
            "lp8nmnbkyv6z6fhl5izaq4l1v6z2qq1x-hello.txt;sha256:0qd9gwb4fpfkzh40a160wq4ibxyfd5c6saxyxi0gaasickdn6s7n;128;"
        );
        let expected_sig = "jix-test-1:jwxO3MyYCR6AY76OeKl8/Rc0LjY28Vz8DUsExRLo1f+kqibxfQxpenaGkG6xv8ZpURMKxjDu6sn5FlaIcmi6CQ==";

        let parsed_64 = NixSigningKey::parse(sec_str).unwrap();
        assert_eq!(parsed_64.key_name(), "jix-test-1");
        assert_eq!(parsed_64.public_key_nix(), expected_pub);
        assert_eq!(parsed_64.sign_fingerprint(fingerprint), expected_sig);

        // Also accept a 32-byte seed-only Nix secret key and produce identical output.
        let raw_64 = base64_decode(sec_str.split_once(':').unwrap().1.trim()).unwrap();
        let seed_only_str = format!("jix-test-1:{}", base64_encode(&raw_64[..32]));
        let parsed_32 = NixSigningKey::parse(&seed_only_str).unwrap();
        assert_eq!(parsed_32.public_key_nix(), expected_pub);
        assert_eq!(parsed_32.sign_fingerprint(fingerprint), expected_sig);

        // Verify with NixPublicKey!
        let pub_key = NixPublicKey::parse(expected_pub).unwrap();
        assert_eq!(pub_key.key_name(), "jix-test-1");
        assert!(pub_key.verify_fingerprint(fingerprint, expected_sig));
        assert!(
            !pub_key.verify_fingerprint("1;/nix/store/00000000000000000000000000000000-tampered;sha256:0qd9gwb4fpfkzh40a160wq4ibxyfd5c6saxyxi0gaasickdn6s7n;128;", expected_sig),
            "tampered fingerprint must be rejected"
        );
        assert!(
            !pub_key.verify_fingerprint(fingerprint, "other-key:AAAA"),
            "mismatched key name must be rejected"
        );
    }

    #[test]
    fn ed25519_curve_constants_and_rfc8032_verification() {
        // Verify D and SQRT_M1 constants algebraically.
        let d = Fe::from_bytes_unchecked(&D_BYTES);
        assert_eq!(d.add(d).to_bytes(), D2.to_bytes());
        let sqrt_m1 = Fe::from_bytes_unchecked(&SQRT_M1_BYTES);
        assert_eq!(sqrt_m1.square().add(Fe::ONE).to_bytes(), [0u8; 32]);

        // Base point decode round-trip.
        let base_enc = ExtendedPoint::BASE.encode();
        let base_dec = ExtendedPoint::decode(&base_enc).expect("base point must decode");
        assert_eq!(base_dec.encode(), base_enc);

        // Verify all 3 RFC 8032 test vectors and tamper rejection.
        let vectors: &[(&str, &[u8])] = &[
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                b"",
            ),
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                &[0x72],
            ),
            (
                "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
                &[0xaf, 0x82],
            ),
        ];
        for &(seed_hex, msg) in vectors {
            let key = SigningKey::from_seed(hex_to_32(seed_hex));
            let pk = key.public_key_bytes();
            let sig = key.sign(msg);
            assert!(verify_ed25519(&pk, msg, &sig), "valid sig must verify");

            // Flip 1 bit in signature -> must reject
            let mut bad_sig = sig;
            bad_sig[0] ^= 0x01;
            assert!(!verify_ed25519(&pk, msg, &bad_sig), "corrupted R must fail");

            let mut bad_s = sig;
            bad_s[32] ^= 0x01;
            assert!(!verify_ed25519(&pk, msg, &bad_s), "corrupted S must fail");

            // Non-canonical S >= L -> must reject
            let mut non_canon = sig;
            non_canon[63] = 0xff;
            assert!(!verify_ed25519(&pk, msg, &non_canon), "S >= L must fail");

            // Tampered message -> must reject
            let mut bad_msg = msg.to_vec();
            bad_msg.push(0x42);
            assert!(!verify_ed25519(&pk, &bad_msg, &sig), "wrong msg must fail");
        }
    }

    #[test]
    fn nix_signing_key_validation_errors() {
        assert!(NixSigningKey::parse("no-colon").is_err());
        assert!(NixSigningKey::parse(":AAAA").is_err());
        assert!(NixSigningKey::parse("cache-1:").is_err());
        assert!(NixSigningKey::parse("bad name:AAAA").is_err());
        assert!(NixSigningKey::parse("cache-1:not-valid-base64!").is_err());
        // Valid base64, wrong key length (6 bytes = "secret")
        assert!(NixSigningKey::parse("cache-1:c2VjcmV0").is_err());

        // Corrupted embedded public key byte in 64-byte secret key
        let mut raw = base64_decode(
            "Ze29c9euOQEeGSMAcpVVEkLr7NcHQZmXNTDNwV5ZtoqNpA/PdMBDA7bdPyPZz2iz+65moXjYdjrenduHnjEiiA==",
        )
        .unwrap();
        raw[63] ^= 0x01;
        let corrupted = format!("jix-test-1:{}", base64_encode(&raw));
        let err = NixSigningKey::parse(&corrupted).unwrap_err();
        assert!(err.contains("does not match seed"), "unexpected err: {err}");
    }

    #[test]
    fn base64_roundtrip_and_rfc4648_vectors() {
        let cases: &[(&[u8], &str)] = &[
            (b"", ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"fooba", "Zm9vYmE="),
            (b"foobar", "Zm9vYmFy"),
        ];
        for &(raw, enc) in cases {
            assert_eq!(base64_encode(raw), enc);
            assert_eq!(base64_decode(enc).unwrap(), raw);
        }
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("Z===").is_err());
        assert!(base64_decode("Zh==").is_err()); // non-zero trailing bits
    }
}
