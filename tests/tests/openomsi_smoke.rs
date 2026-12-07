#![cfg(not(target_arch = "wasm32"))]

use wgpu::*;

#[test]
#[ignore = "requires an explicitly selected graphics backend"]
fn render_and_readback() {
    let backend = match std::env::var("OPENOMSI_TEST_BACKEND").as_deref() {
        Ok("dx12") => Backends::DX12,
        Ok("vulkan") => Backends::VULKAN,
        Ok("gl") => Backends::GL,
        Ok("metal") => Backends::METAL,
        _ => panic!("set OPENOMSI_TEST_BACKEND to dx12, vulkan, gl or metal"),
    };
    let mut desc = InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = backend;
    let instance = Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::LowPower,
        force_fallback_adapter: backend == Backends::DX12,
        compatible_surface: None,
    }))
    .expect("required graphics adapter unavailable");
    let info = adapter.get_info();
    println!("adapter: {info:?}");
    assert_eq!(Backends::from(info.backend), backend);

    let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
        required_limits: Limits::downlevel_defaults(),
        ..Default::default()
    }))
    .expect("request device");

    let shader = device.create_shader_module(ShaderModuleDescriptor {
        label: Some("openOMSI CI"),
        source: ShaderSource::Wgsl(
            r"
            @vertex
            fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                let p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
                return vec4f(p[i], 0.0, 1.0);
            }

            @fragment
            fn fs() -> @location(0) vec4f {
                return vec4f(1.0, 0.0, 0.0, 1.0);
            }
            "
            .into(),
        ),
    });
    let pipeline = |topology| {
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: PrimitiveState {
                topology,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(TextureFormat::Rgba8Unorm.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let points = pipeline(PrimitiveTopology::PointList);
    let triangles = pipeline(PrimitiveTopology::TriangleList);
    let size = Extent3d {
        width: 4,
        height: 4,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor::default());
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 1024,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    for _ in 0..4 {
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&points);
            pass.draw(0..1, 0..1);
            pass.set_pipeline(&triangles);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(&triangles);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |result| tx.send(result).unwrap());
        device.poll(PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        for row in data.chunks_exact(256) {
            for pixel in row[..16].chunks_exact(4) {
                assert_eq!(pixel, &[255, 0, 0, 255]);
            }
        }
        drop(data);
        buffer.unmap();
    }
}
