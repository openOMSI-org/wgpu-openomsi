//! Tests for the barriers and staging buffers of `Queue::write_buffer`.

use wgpu_test::{
    gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.extend([
        WRITE_AFTER_SHADER_READ,
        WRITES_TO_ONE_BUFFER_IN_ONE_BATCH,
        WRITE_TO_BUFFER_DESTROYED_BEFORE_SUBMIT,
        STAGING_BUFFERS_OF_MANY_SIZES,
    ]);
}

const COPY_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> input: array<vec4<u32>, 16>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<u32>, 16>;

@compute @workgroup_size(16)
fn main(@builtin(local_invocation_index) i: u32) {
    output[i] = input[i];
}
"#;

const WORDS: usize = 64;
const BYTES: u64 = (WORDS * 4) as u64;

fn words(value: u32) -> Vec<u8> {
    bytemuck::cast_slice(&[value; WORDS]).to_vec()
}

async fn read(ctx: &TestingContext, buffer: &wgpu::Buffer, size: u64) -> Vec<u8> {
    let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, size);
    ctx.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, Result::unwrap);
    ctx.async_poll(wgpu::PollType::wait_indefinitely())
        .await
        .unwrap();
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    readback.unmap();
    bytes
}

#[gpu_test]
static WRITE_AFTER_SHADER_READ: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default().test_features_limits())
    .run_async(|ctx| async move {
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(COPY_SHADER.into()),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let input = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("input"),
            size: BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let outputs: Vec<_> = (0..4)
            .map(|_| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("output"),
                    size: BYTES,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();

        // Each submission's shader reads the value written just before it,
        // and the next write must wait for that read.
        for (value, output) in (1u32..).zip(&outputs) {
            ctx.queue.write_buffer(&input, 0, &words(value));
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: output.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            ctx.queue.submit([encoder.finish()]);
        }

        for (value, output) in (1u32..).zip(&outputs) {
            assert_eq!(read(&ctx, output, BYTES).await, words(value));
        }
    });

#[gpu_test]
static WRITES_TO_ONE_BUFFER_IN_ONE_BATCH: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(|ctx| async move {
        let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("destination"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let other = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("other"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for round in 0..4u32 {
            // The later writes overlap the first one and must land after it.
            ctx.queue.write_buffer(&dst, 0, &words(round * 10 + 1));
            ctx.queue.write_buffer(&other, 0, &words(round * 10 + 5));
            ctx.queue
                .write_buffer(&dst, 16, &words(round * 10 + 2)[..64]);
            ctx.queue
                .write_buffer(&dst, 32, &words(round * 10 + 3)[..16]);

            let bytes = read(&ctx, &dst, BYTES).await;
            let words: &[u32] = bytemuck::cast_slice(&bytes);
            let first = round * 10;
            assert!(words[..4].iter().all(|&w| w == first + 1));
            assert!(words[4..8].iter().all(|&w| w == first + 2));
            assert!(words[8..12].iter().all(|&w| w == first + 3));
            assert!(words[12..20].iter().all(|&w| w == first + 2));
            assert!(words[20..].iter().all(|&w| w == first + 1));

            let other_bytes = read(&ctx, &other, BYTES).await;
            assert_eq!(other_bytes, self::words(round * 10 + 5));
        }
    });

#[gpu_test]
static WRITE_TO_BUFFER_DESTROYED_BEFORE_SUBMIT: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(|ctx| async move {
        let kept = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kept"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for value in 1..=3u32 {
            let destroyed = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("destroyed"),
                size: BYTES,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&destroyed, 0, &words(value));
            destroyed.destroy();
            drop(destroyed);
            ctx.queue.write_buffer(&kept, 0, &words(value));
            assert_eq!(read(&ctx, &kept, BYTES).await, words(value));
        }
    });

#[gpu_test]
static STAGING_BUFFERS_OF_MANY_SIZES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(TestParameters::default())
    .run_async(|ctx| async move {
        const SIZES: [usize; 7] = [4, 260, 4096, 4100, 65_540, 300_000, 1_200_004];
        let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("destination"),
            size: SIZES[SIZES.len() - 1] as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Later rounds reuse the staging buffers of earlier ones, whose
        // contents are larger than the next upload.
        for round in 0..3u8 {
            for (index, &size) in SIZES.iter().rev().enumerate() {
                let value = round * 16 + index as u8 + 1;
                ctx.queue
                    .write_buffer(&dst, 0, &vec![0; SIZES[SIZES.len() - 1]]);
                ctx.queue.write_buffer(&dst, 0, &vec![value; size]);
                let bytes = read(&ctx, &dst, SIZES[SIZES.len() - 1] as u64).await;
                assert!(bytes[..size].iter().all(|&b| b == value), "size {size}");
                assert!(bytes[size..].iter().all(|&b| b == 0), "size {size}");
            }
        }
    });
