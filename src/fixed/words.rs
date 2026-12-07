// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Safe word-packing traits (`Words32`, `Words64`) for `[i32]` and `[i16]` scratch buffers.

/// Loads a big-endian `i32` packed into two consecutive `i16` words (zero `unsafe`).
#[inline(always)]
pub fn load_i32_from_i16(buf: &[i16], off: usize) -> i32 {
    (((buf[off] as u16 as u32) << 16) | (buf[off + 1] as u16 as u32)) as i32
}

/// Stores an `i32` into two consecutive big-endian `i16` words (zero `unsafe`).
#[inline(always)]
pub fn store_i32_to_i16(buf: &mut [i16], off: usize, v: i32) {
    let u = v as u32;
    buf[off] = (u >> 16) as u16 as i16;
    buf[off + 1] = u as u16 as i16;
}

/// Loads a big-endian `i64` packed into four consecutive `i16` words (zero `unsafe`).
#[inline(always)]
pub fn load_i64_from_i16(buf: &[i16], off: usize) -> i64 {
    let b0 = buf[off] as u16 as u64;
    let b1 = buf[off + 1] as u16 as u64;
    let b2 = buf[off + 2] as u16 as u64;
    let b3 = buf[off + 3] as u16 as u64;
    ((b0 << 48) | (b1 << 32) | (b2 << 16) | b3) as i64
}

/// Stores an `i64` into four consecutive big-endian `i16` words (zero `unsafe`).
#[inline(always)]
pub fn store_i64_to_i16(buf: &mut [i16], off: usize, v: i64) {
    let u = v as u64;
    buf[off] = (u >> 48) as u16 as i16;
    buf[off + 1] = (u >> 32) as u16 as i16;
    buf[off + 2] = (u >> 16) as u16 as i16;
    buf[off + 3] = u as u16 as i16;
}

/// Storage of `i32` words: native `[i32]` or `[i16]` with two big-endian words per value.
pub trait Words32 {
    /// Loads word `i`.
    fn ld(&self, i: usize) -> i32;
    /// Stores word `i`.
    fn st(&mut self, i: usize, v: i32);
}

impl Words32 for [i32] {
    #[inline(always)]
    fn ld(&self, i: usize) -> i32 {
        self.get(i).copied().unwrap_or(0)
    }

    #[inline(always)]
    fn st(&mut self, i: usize, v: i32) {
        if let Some(slot) = self.get_mut(i) {
            *slot = v;
        }
    }
}

impl Words32 for [i16] {
    #[inline(always)]
    fn ld(&self, i: usize) -> i32 {
        let off = 2 * i;
        let (Some(&hi), Some(&lo)) = (self.get(off), self.get(off + 1)) else {
            return 0;
        };
        (((hi as u16 as u32) << 16) | (lo as u16 as u32)) as i32
    }

    #[inline(always)]
    fn st(&mut self, i: usize, v: i32) {
        let off = 2 * i;
        let u = v as u32;
        if let Some(slot) = self.get_mut(off) {
            *slot = (u >> 16) as u16 as i16;
        }
        if let Some(slot) = self.get_mut(off + 1) {
            *slot = u as u16 as i16;
        }
    }
}

/// `i64` accumulators stored in `[i16]` (4 words/value) or `[i32]` (2 words/value).
pub trait Words64: Words32 {
    /// Loads `i64` slot `i`.
    fn ld64(&self, i: usize) -> i64;
}

impl Words64 for [i16] {
    #[inline(always)]
    fn ld64(&self, i: usize) -> i64 {
        load_i64_from_i16(self, 4 * i)
    }
}

impl Words64 for [i32] {
    #[inline(always)]
    fn ld64(&self, i: usize) -> i64 {
        ((self[2 * i] as i64) << 32) | (self[2 * i + 1] as u32 as i64)
    }
}
