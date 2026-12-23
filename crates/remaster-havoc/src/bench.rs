//! Headless Vulkan GPU + CPU frame profiler (`--bench <frames>`).
//!
//! Runs a level offscreen with zero vsync or swapchain stall, recording
//! per-pass Vulkan hardware timestamps (`TIMESTAMP_QUERY_INSIDE_ENCODERS`)
//! alongside CPU simulation, character posing, and command-encoding timings.

use std::path::Path;
use std::time::Instant;

use egui_wgpu::wgpu;

use crate::assets::AssetHub;
use crate::capture;
use crate::climate::Climates;
use crate::data::GameData;
use crate::render::post::PostOverrides;
use crate::render::water::WaterInput;
use crate::render::wind::{self, Wind};
use crate::render::{self, CameraUniform, FlyCamera, GpuProfiler, LevelScene, Renderer, GPU_STAGES};
use crate::settings::{DlssMode, Language, Settings};
use crate::viewer;

#[allow(clippy::too_many_arguments)]
pub fn run(
    settings: &Settings,
    data: &GameData,
    level_name: &str,
    camera_override: Option<FlyCamera>,
    size: (u32, u32),
    frames: usize,
    modern: bool,
    dlss_mode: DlssMode,
    screenshot_path: Option<&Path>,
    era_transition: Option<f32>,
) -> Result<(), String> {
    let instance = crate::gpu::create_instance();
    let adapter = crate::gpu::request_adapter(&instance, None)?;
    let info = adapter.get_info();
    let ts_features = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    let has_ts = adapter.features().contains(ts_features);
    let optional_hdr = crate::gpu::select_hdr_feature(&adapter);
    let required_features = (if has_ts { ts_features } else { wgpu::Features::empty() }) | optional_hdr;
    let (device, queue) = render::dlss::request_device_with_ngx(
        &adapter,
        &wgpu::DeviceDescriptor {
            label: Some("remaster-havoc bench"),
            required_features,
            required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
            experimental_features: Default::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: Default::default(),
        },
    )?;

    let surface_format = wgpu::TextureFormat::Rgba8Unorm;
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench target"),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: surface_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&Default::default());

    let assets = AssetHub::new(settings.rework()).current();
    let archives: Vec<_> = data.archives.iter().filter(|(n, _)| n.starts_with("tex32")).cloned().collect();
    let load_t0 = Instant::now();
    let (scene_data, _hud, start_cam, _sound) = viewer::load(&data.dir, level_name, &archives, &assets, Language::English)?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1000.0;

    let mut renderer = Renderer::new(&device, surface_format);
    renderer.set_dlss_mode(dlss_mode);
    if has_ts {
        renderer.profiler = Some(GpuProfiler::new(&device, &queue));
    }

    let upload_t0 = Instant::now();
    let mut scene = LevelScene::upload(&device, &queue, &mut renderer, scene_data);
    scene.set_modern(&device, &queue, &mut renderer, modern);
    scene.set_shadows(true);
    scene.set_lights(&queue, true, settings.display.effective_light_shadow_slots());
    scene.set_character_ai(true);
    scene.profile_update = true;
    let upload_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;

    let camera = camera_override.unwrap_or(start_cam);
    let climate = Climates::load(&assets.rework.wind_file()).for_level(level_name);
    let mut wind = Wind::new(wind::seed_of(level_name), camera.position, climate);

    let dt = 1.0 / 60.0_f32;
    let warmup = 45usize;
    let aspect = size.0 as f32 / size.1.max(1) as f32;

    let mut cpu_update_us = Vec::with_capacity(frames);
    let mut cpu_encode_us = Vec::with_capacity(frames);
    let mut upd_profiles = Vec::with_capacity(frames);
    let mut gpu_stage_us = vec![[0.0f64; 13]; frames];
    let mut gpu_total_us = Vec::with_capacity(frames);

    // 1. Standalone 120-tick pure r3-sim benchmark (isolated from posing/rendering)
    let sim_ticks = 120usize;
    let sim_t0 = Instant::now();
    if let Some(w) = scene.world_mut() {
        for _ in 0..sim_ticks {
            w.step(dt);
        }
    }
    let pure_sim_us = sim_t0.elapsed().as_secs_f64() * 1e6 / sim_ticks as f64;

    // 2. Full frame benchmark (warmup + measured steady-state)
    let mut elapsed = 0.0f32;
    for frame_idx in 0..(warmup + frames) {
        elapsed += dt;
        wind.update(dt, camera.position);
        let wind_u = wind.uniform();

        let t_upd0 = Instant::now();
        scene.update_characters(&device, &queue, dt, &camera, false);
        scene.update_cloth(&queue, dt, elapsed, &wind_u, camera.position);
        let upd_us = t_upd0.elapsed().as_secs_f64() * 1e6;

        let mut cam_u = CameraUniform {
            view_proj: camera.view_proj(aspect).to_cols_array_2d(),
            eye: [camera.position.x, camera.position.y, camera.position.z, 1.0],
            time: [elapsed, if modern { 1.0 } else { 0.0 }, 0.0, 0.0],
            fog_color: [0.0; 4],
            fog: [0.0; 4],
            background: [0.05, 0.07, 0.12, 1.0],
            clip: [0.0; 4],
            wind: wind_u,
            water_boxes: [[0.0; 4]; 4],
            water_zs: [-1.0e9; 4],
        };
        cam_u.set_fog(scene.fog_at(camera.position));

        let water_input = WaterInput {
            focus: camera.position.truncate(),
            dt,
            drops: scene.take_splash_drops(),
        };

        let t_enc0 = Instant::now();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
        let pre_cmds = renderer.draw(&device, &queue, &mut encoder, &target_view, size, &scene, &cam_u, &water_input, PostOverrides::default());
        let cmd = encoder.finish();
        let enc_us = t_enc0.elapsed().as_secs_f64() * 1e6;

        let t_sub0 = Instant::now();
        queue.submit(pre_cmds.into_iter().chain(std::iter::once(cmd)));
        let stage_us = if let Some(prof) = renderer.profiler.as_ref() {
            prof.read_us(&device)
        } else {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            [0.0; 13]
        };
        let wall_gpu_us = t_sub0.elapsed().as_secs_f64() * 1e6;

        if frame_idx >= warmup {
            let i = frame_idx - warmup;
            cpu_update_us.push(upd_us);
            cpu_encode_us.push(enc_us);
            upd_profiles.push(scene.last_update_profile);
            gpu_stage_us[i] = stage_us;
            let sum_gpu: f64 = if has_ts { stage_us.iter().sum() } else { wall_gpu_us };
            gpu_total_us.push(sum_gpu);
        }
    }
    let vram = renderer.vram_breakdown(&scene);

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let pct_of = |v: &[f64], p: f64| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.total_cmp(b));
        s[((s.len() as f64 * p) as usize).min(s.len().saturating_sub(1))]
    };

    let m_upd = mean(&cpu_update_us);
    let m_enc = mean(&cpu_encode_us);
    let m_cpu = m_upd + m_enc;
    let m_gpu = mean(&gpu_total_us);
    let p50_gpu = pct_of(&gpu_total_us, 0.50);
    let p95_gpu = pct_of(&gpu_total_us, 0.95);
    let mode_tag = match renderer.active_dlss_mode(modern) {
        Some(m) => format!("Modern + DLSS {}", m.label()),
        None if modern && dlss_mode.is_enabled() => format!("Modern (DLSS {} unavailable -> 4x MSAA)", dlss_mode.label()),
        None if modern => "Modern 4x MSAA".to_owned(),
        None => "Classic".to_owned(),
    };

    if let Some(path) = screenshot_path {
        if let Some(fixed_t) = era_transition {
            // Capture opposite era snapshot and render frozen transition frame at `fixed_t`
            let wind_u = wind.uniform();
            let mut cam_u = CameraUniform {
                view_proj: camera.view_proj(aspect).to_cols_array_2d(),
                eye: [camera.position.x, camera.position.y, camera.position.z, 0.0],
                time: [elapsed, if !modern { 1.0 } else { 0.0 }, 0.0, 0.0],
                fog_color: [0.0; 4],
                fog: [0.0; 4],
                background: [0.05, 0.07, 0.12, 1.0],
                clip: [0.0; 4],
                wind: wind_u,
                water_boxes: [[0.0; 4]; 4],
                water_zs: [-1.0e9; 4],
            };
            cam_u.set_fog(scene.fog_at(camera.position));
            let water_input = WaterInput { focus: camera.position.truncate(), dt: 0.0, drops: Vec::new() };
            scene.set_modern(&device, &queue, &mut renderer, !modern);
            scene.set_lights(&queue, true, if !modern { settings.display.effective_light_shadow_slots() } else { 0 });
            scene.update_characters(&device, &queue, 0.0, &camera, false);
            renderer.capture_era_snapshot(&device, &queue, size, &scene, &cam_u, &water_input, PostOverrides::default(), modern, Some(fixed_t));
            scene.set_modern(&device, &queue, &mut renderer, modern);
            scene.set_lights(&queue, true, if modern { settings.display.effective_light_shadow_slots() } else { 0 });
            scene.update_characters(&device, &queue, 0.0, &camera, false);
            cam_u.time[1] = if modern { 1.0 } else { 0.0 };
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench transition shot") });
            let pre_cmds = renderer.draw(&device, &queue, &mut encoder, &target_view, size, &scene, &cam_u, &water_input, PostOverrides::default());
            queue.submit(pre_cmds.into_iter().chain(std::iter::once(encoder.finish())));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        capture::save_png(&device, &queue, &target_tex, path)?;
        println!("Saved benchmark screenshot to {}", path.display());
    }

    println!("==========================================================================");
    println!(
        "BENCH {} ({}) @ {}x{} | GPU: {} ({:?}) | {} frames",
        level_name, mode_tag, size.0, size.1, info.name, info.backend, frames
    );
    println!(
        "Load: {:.1} ms (CPU) + {:.1} ms (GPU upload) | Tris: {} | Draws: {}",
        load_ms,
        upload_ms,
        scene.triangles(),
        scene.draws.len()
    );
    println!("--------------------------------------------------------------------------");
    println!(
        "CPU total: {:7.1} us ({:5.2} ms)  [pure r3-sim: {:6.1} us | update+pose: {:6.1} us | encode: {:6.1} us]",
        m_cpu,
        m_cpu / 1000.0,
        pure_sim_us,
        m_upd,
        m_enc
    );
    let avg_p = |f: fn(&render::UpdateProfile) -> f64| upd_profiles.iter().map(f).sum::<f64>() / upd_profiles.len().max(1) as f64;
    println!(
        "  update split (us): sim={:6.1} | movers={:6.1} ({:.1}/f, {:.0} v/f) | pose={:6.1} ({:.0} vis, {:.0} pv, {:.0} tt) | fx={:6.1} | misc={:5.1} | up={:5.1} | cloth={:5.1}",
        avg_p(|p| p.sim_us),
        avg_p(|p| p.movers_us),
        avg_p(|p| p.movers_updated as f64),
        avg_p(|p| p.mover_verts_written as f64),
        avg_p(|p| p.pose_us),
        avg_p(|p| p.chars_visible as f64),
        avg_p(|p| p.plain_verts as f64),
        avg_p(|p| p.tess_tris as f64),
        avg_p(|p| p.effects_us),
        avg_p(|p| p.misc_us),
        avg_p(|p| p.upload_us),
        avg_p(|p| p.cloth_us),
    );
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    println!(
        "VRAM est: {:6.1} MB  [targets:{:5.1} | sun:{:4.1} | pt_sh:{:4.1} | ao/ssr:{:4.1} | water:{:5.1} | fl/gr:{:4.1} | post:{:4.1} | df/rn:{:4.1} | geo:{:5.1} | tex:{:5.1} | dyn:{:4.1}]",
        mb(vram.total_bytes()),
        mb(vram.scene_targets),
        mb(vram.shadow_sun),
        mb(vram.shadow_point),
        mb(vram.ao_ssgi_ssr),
        mb(vram.water),
        mb(vram.flame_godrays),
        mb(vram.post),
        mb(vram.deform_rain),
        mb(vram.level_geo),
        mb(vram.level_tex),
        mb(vram.dynamic_geo),
    );
    println!(
        "GPU total: {:7.1} us ({:5.2} ms)  [p50: {:5.2} ms | p95: {:5.2} ms]  => uncapped ~{:.0} FPS",
        m_gpu,
        m_gpu / 1000.0,
        p50_gpu / 1000.0,
        p95_gpu / 1000.0,
        1_000_000.0 / m_cpu.max(p50_gpu).max(1.0)
    );
    if has_ts {
        println!("GPU pass breakdown (mean / p50 / p95 us):");
        for (s_idx, name) in GPU_STAGES.iter().enumerate() {
            let vals: Vec<f64> = gpu_stage_us.iter().map(|a| a[s_idx]).collect();
            let sm = mean(&vals);
            let s50 = pct_of(&vals, 0.50);
            let sp = pct_of(&vals, 0.95);
            let pct = if m_gpu > 0.0 { sm / m_gpu * 100.0 } else { 0.0 };
            println!("  {:24} {:7.1} us  (p50 {:7.1} | p95 {:7.1})  {:5.1}%", name, sm, s50, sp, pct);
        }
    }
    println!("==========================================================================");
    // Shut down Renderer (and NVIDIA NGX) cleanly BEFORE `device` drops.
    drop(scene);
    drop(renderer);
    let _ = render::SAMPLES;
    Ok(())
}
