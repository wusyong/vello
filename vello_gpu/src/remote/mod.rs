// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Rendering in two processes: a [`Recorder`] prepares scenes without a GPU and writes the passes
//! that render them as plain words, and a [`Player`] with a GPU reads the words, checks them, and
//! executes the passes.
//!
//! The player doesn't trust the words. Whatever they are, playing them neither panics nor reads or
//! writes anything but the player's own textures, the bound textures and the given targets.

#[cfg(feature = "wgpu")]
mod player;
mod recorder;
mod wire;

/// What a batch may have. A [`Recorder`] refuses scenes that would take a batch past it, and a
/// [`Player`] refuses batches that are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchLimits {
    /// Operations, render passes and changes of the passes' textures: what encoding a batch takes
    /// time for.
    pub commands: u32,
    /// The batch's size in bytes, which is about what a player uploads for it.
    pub bytes: usize,
}

#[cfg(feature = "wgpu")]
pub use player::{PlayError, Player, PlayerPrograms};
pub use recorder::Recorder;
