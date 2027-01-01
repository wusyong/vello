// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Blend modes that the GPU's fixed-function blending draws.

use vello_common::peniko::{BlendMode, Compose, Mix};

/// How a run of strips is blended with what its target has.
///
/// These are the modes `src * a + dst * b` can do whose result with the source scaled by the
/// coverage is the one lerped by it, so a strip's coverage only has to be multiplied into its
/// premultiplied color, as for source-over. They are drawn in the draw's own pass, multiplying
/// once more (see [`Self::then`]). The others need a layer and a blend pass.
#[repr(u8)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum StripBlend {
    #[default]
    SrcOver = 0,
    Plus = 1,
    DestOver = 2,
    DestOut = 3,
    SrcAtop = 4,
    Xor = 5,
    Screen = 6,
    Multiply = 7,
    Exclusion = 8,
}

impl StripBlend {
    #[cfg(feature = "wgpu")]
    pub(crate) const COUNT: usize = 9;

    #[cfg(feature = "wgpu")]
    const ALL: [Self; Self::COUNT] = [
        Self::SrcOver,
        Self::Plus,
        Self::DestOver,
        Self::DestOut,
        Self::SrcAtop,
        Self::Xor,
        Self::Screen,
        Self::Multiply,
        Self::Exclusion,
    ];

    /// `None` if `mode` needs a layer.
    pub(crate) fn of(mode: BlendMode) -> Option<Self> {
        Some(match (mode.mix, mode.compose) {
            (Mix::Normal, Compose::SrcOver) => Self::SrcOver,
            (Mix::Normal, Compose::Plus) => Self::Plus,
            (Mix::Normal, Compose::DestOver) => Self::DestOver,
            (Mix::Normal, Compose::DestOut) => Self::DestOut,
            (Mix::Normal, Compose::SrcAtop) => Self::SrcAtop,
            (Mix::Normal, Compose::Xor) => Self::Xor,
            (Mix::Screen, Compose::SrcOver) => Self::Screen,
            (Mix::Multiply, Compose::SrcOver) => Self::Multiply,
            (Mix::Exclusion, Compose::SrcOver) => Self::Exclusion,
            _ => return None,
        })
    }

    /// What a draw is blended with once more, right after.
    ///
    /// Multiplying is three terms, `src * dst + dst * (1 - src_alpha) + src * (1 - dst_alpha)`: the
    /// first two are blended at once, and leave the alpha there is, and the last is destination-over.
    pub(crate) fn then(self) -> Option<Self> {
        (self == Self::Multiply).then_some(Self::DestOver)
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn from_u32(value: u32) -> Option<Self> {
        Self::ALL.get(value as usize).copied()
    }

    /// What the premultiplied source and what is there are multiplied by.
    #[cfg(feature = "wgpu")]
    pub(crate) fn state(self) -> wgpu::BlendState {
        use wgpu::BlendFactor::{
            Dst, DstAlpha, One, OneMinusDst, OneMinusDstAlpha, OneMinusSrc, OneMinusSrcAlpha, Zero,
        };

        let (src_factor, dst_factor) = match self {
            Self::SrcOver => (One, OneMinusSrcAlpha),
            Self::Plus => (One, One),
            Self::DestOver => (OneMinusDstAlpha, One),
            Self::DestOut => (Zero, OneMinusSrcAlpha),
            Self::SrcAtop => (DstAlpha, OneMinusSrcAlpha),
            Self::Xor => (OneMinusDstAlpha, OneMinusSrcAlpha),
            Self::Screen => (One, OneMinusSrc),
            Self::Multiply => (Dst, OneMinusSrcAlpha),
            Self::Exclusion => (OneMinusDst, OneMinusSrc),
        };
        let color = wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        let alpha = if self == Self::Exclusion {
            wgpu::BlendComponent::OVER
        } else {
            color
        };
        wgpu::BlendState { color, alpha }
    }

    /// The same as `blendFuncSeparate`'s arguments.
    #[cfg(all(target_arch = "wasm32", feature = "webgl"))]
    pub(crate) fn factors(self) -> [u32; 4] {
        use web_sys::WebGl2RenderingContext as Gl;

        let (source, target) = match self {
            Self::SrcOver => (Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA),
            Self::Plus => (Gl::ONE, Gl::ONE),
            Self::DestOver => (Gl::ONE_MINUS_DST_ALPHA, Gl::ONE),
            Self::DestOut => (Gl::ZERO, Gl::ONE_MINUS_SRC_ALPHA),
            Self::SrcAtop => (Gl::DST_ALPHA, Gl::ONE_MINUS_SRC_ALPHA),
            Self::Xor => (Gl::ONE_MINUS_DST_ALPHA, Gl::ONE_MINUS_SRC_ALPHA),
            Self::Screen => (Gl::ONE, Gl::ONE_MINUS_SRC_COLOR),
            Self::Multiply => (Gl::DST_COLOR, Gl::ONE_MINUS_SRC_ALPHA),
            Self::Exclusion => (Gl::ONE_MINUS_DST_COLOR, Gl::ONE_MINUS_SRC_COLOR),
        };
        let (source_alpha, target_alpha) = if self == Self::Exclusion {
            (Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA)
        } else {
            (source, target)
        };
        [source, target, source_alpha, target_alpha]
    }
}
