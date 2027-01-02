// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! What a player of recorded batches uploads.

use super::{GpuResources, UploadStagingBelt};
use crate::render::common::{DataTextureTooLarge, ScratchTexture};
use crate::render::wgpu::passes::Programs;
use core::num::NonZeroU64;
use vello_common::geometry::RectU16;
use wgpu::{CommandEncoder, Device, Extent3d, Texture, TextureView};

impl UploadStagingBelt {
    /// Write `pixels`, or transparent ones, into `region` of an RGBA8 texture, in the order of the
    /// encoder's other commands.
    pub(crate) fn upload_texture_region(
        &mut self,
        encoder: &mut CommandEncoder,
        texture: &Texture,
        region: RectU16,
        pixels: Option<&[u8]>,
    ) {
        let row = usize::from(region.width()) * 4;
        let bytes_per_row = (row as u32).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(bytes_per_row) * u64::from(region.height());
        let Some(size) = NonZeroU64::new(size) else {
            return;
        };
        let slice = self.allocate(size, NonZeroU64::new(4).unwrap());
        {
            let mut view = slice
                .get_mapped_range_mut()
                .expect("staging buffer must be mapped");
            for y in 0..usize::from(region.height()) {
                let start = y * bytes_per_row as usize;
                let mut target = view.slice(start..start + row);
                match pixels {
                    Some(pixels) => target.copy_from_slice(&pixels[y * row..][..row]),
                    None => target.fill(0),
                }
            }
        }
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: slice.buffer(),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: slice.offset(),
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: u32::from(region.x0),
                    y: u32::from(region.y0),
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            Extent3d {
                width: u32::from(region.width()),
                height: u32::from(region.height()),
                depth_or_array_layers: 1,
            },
        );
    }
}

impl GpuResources {
    /// The bytes of its textures, of the buffer of its strips and of those it uploads by. What a
    /// driver adds to lay them out isn't in it.
    pub(crate) fn bytes(&self) -> u64 {
        let data = [
            self.alphas_texture.texture(),
            &self.encoded_paints_texture.texture().texture,
            &self.gradient_texture.texture().texture,
            &self.filter_data_texture.texture().texture,
        ];
        let layers = self.layer_textures.iter().flatten();
        let views = layers
            .chain(self.scratch_texture.as_ref().map(ScratchTexture::get))
            .chain([&self.placeholder_external_texture_view]);
        let textures = self.atlas_textures.iter().chain(data);
        textures
            .chain(views.map(TextureView::texture))
            .map(|texture| {
                texture
                    .format()
                    .theoretical_memory_footprint(texture.size())
            })
            .chain([self.strips_arena.buffer.size(), self.staging_belt.bytes()])
            .sum()
    }

    /// The data part of [`prepare`](Self::prepare) for scenes that were encoded elsewhere, whose
    /// `gradients` are empty if they haven't changed. Returns whether the coverage has a new
    /// texture. The staging belt must be prepared already.
    pub(crate) fn prepare_data(
        &mut self,
        device: &Device,
        programs: &Programs,
        encoder: &mut CommandEncoder,
        alphas: &[u8],
        paints: &[u8],
        filters: &[u8],
        gradients: &[u8],
    ) -> Result<bool, DataTextureTooLarge> {
        let bound = |label, layout| {
            move |format, width, height| {
                Ok::<_, DataTextureTooLarge>(Self::create_bound_data_texture(
                    device, label, layout, format, width, height,
                ))
            }
        };
        let resized = self
            .alphas_texture
            .ensure_bytes(alphas.len(), |format, width, height| {
                Ok::<_, DataTextureTooLarge>(Self::create_data_texture(
                    device,
                    "Alpha Texture",
                    format,
                    width,
                    height,
                ))
            })?;
        if resized {
            self.strip_layer_bind_groups.clear();
            self.blend_layer_bind_groups.clear();
        }
        self.encoded_paints_texture.ensure_bytes(
            paints.len(),
            bound("Encoded Paints", &programs.encoded_paints_bind_group_layout),
        )?;
        self.filter_data_texture.ensure_bytes(
            filters.len(),
            bound("Filter Data", &programs.filter.bind_group_layout),
        )?;
        self.gradient_texture.ensure_bytes(
            gradients.len(),
            bound("Gradient", &programs.gradient_bind_group_layout),
        )?;

        let belt = &mut self.staging_belt;
        self.alphas_texture.upload(belt, encoder, alphas);
        self.encoded_paints_texture.upload(belt, encoder, paints);
        self.filter_data_texture.upload(belt, encoder, filters);
        self.gradient_texture.upload(belt, encoder, gradients);

        Ok(resized)
    }
}
