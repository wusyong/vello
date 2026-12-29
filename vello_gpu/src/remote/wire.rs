// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! The words a recorder writes and a player reads.
//!
//! A batch begins with the lengths of its data and the data of all its scenes: strips, coverage,
//! paints, filters, and the gradients' ramps where they changed. Then come its operations, each
//! beginning with an [`Op`], which point into the data. Everything is a multiple of four bytes, so
//! that a batch copied into a `Vec<u32>` is aligned for the instances within it.

use crate::GpuStrip;
use alloc::vec::Vec;
use bytemuck::Pod;

/// The words before a batch's data: how much of each kind there is.
pub(crate) const HEADER: usize = 5;

/// What an operation does.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    /// Clears a region of an atlas page.
    AtlasClear = 1,
    /// Writes pixels into a region of an atlas page.
    AtlasWrite = 2,
    /// Renders a scene over an atlas page.
    AtlasScene = 3,
    /// Clears a target and renders a scene into it.
    TargetScene = 4,
}

/// The passes of a scene.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    End = 0,
    Draw = 1,
    Clear = 2,
    Blend = 3,
    Filter = 4,
}

/// How many intermediate textures there are at most, where the settings don't say: a recorder's
/// scenes must stay below what the player makes.
pub(crate) const MAX_LAYER_TEXTURES: usize = 32;

/// What a draw pass renders into, where it isn't a layer texture.
pub(crate) const ROOT: u32 = u32::MAX;
/// A draw pass that samples no layer texture.
pub(crate) const NO_CHILD: u32 = u32::MAX;

/// Append `values`, whose size must be a multiple of four bytes.
pub(crate) fn put<T: Pod>(words: &mut Vec<u32>, values: &[T]) {
    put_bytes(words, bytemuck::cast_slice(values));
}

/// Append `bytes`, padded to whole words.
pub(crate) fn put_bytes(words: &mut Vec<u32>, bytes: &[u8]) {
    let start = words.len();
    words.resize(start + bytes.len().div_ceil(4), 0);
    bytemuck::cast_slice_mut(&mut words[start..])[..bytes.len()].copy_from_slice(bytes);
}

/// A length that a recorder writes: the recorder's vectors are far smaller than `u32::MAX`.
pub(crate) fn len(len: usize) -> u32 {
    u32::try_from(len).expect("recorded data fits into u32")
}

/// Whether `strip` points at coverage.
pub(crate) fn has_coverage(strip: &GpuStrip) -> bool {
    strip.paint_and_rect_flag >> 31 == 0 && strip.dense_width_or_rect_height != 0
}

/// Whether `strip` points at an encoded paint: it isn't drawn from a layer, nor of one color.
pub(crate) fn has_paint(strip: &GpuStrip) -> bool {
    (strip.paint_and_rect_flag >> 29) & 0b11 == 0 && (strip.paint_and_rect_flag >> 26) & 0b111 != 0
}
