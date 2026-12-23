//! Remaster Havoc: a native modern engine for Rayman 3: Hoodlum Havoc.
//! Requires a pre-installed copy of Rayman 3; no original game assets are bundled.
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

mod assets;
mod audio;
mod bench;
mod video;
mod capture;
mod climate;
mod data;
mod fonts;
mod fps;
mod gamepad;
mod gpu;
mod hud;
mod logging;
mod modern;
mod play;
mod render;
mod rework;
mod rework_mesh;
mod save;
mod settings;
mod text;
mod touch;
mod ui;
mod updater;
mod viewer;
mod water_activity;

use std::sync::Arc;

use egui_wgpu::wgpu;
use egui_winit::winit;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

use data::GameData;
use settings::Settings;

struct Running {
    // Drop `renderer` (which shuts down NVIDIA NGX on the Vulkan device) and
    // `egui_renderer` BEFORE `gpu` drops the underlying `wgpu::Device`.
    renderer: render::Renderer,
    egui_renderer: egui_wgpu::Renderer,
    egui_input: egui_winit::State,
    egui: egui::Context,
    gpu: gpu::Gpu,
    window: Arc<Window>,
}

/// Developer options from the command line.
#[derive(Default)]
struct DevOptions {
    /// `--screenshot <file.bmp>`: save a frame after the menu settled, then quit.
    screenshot: Option<std::path::PathBuf>,
    /// `--wait <seconds>`: when to take the screenshot (default 2).
    wait: Option<f64>,
    /// `--era-transition <0.0..1.0>`: freeze a Classic ↔ Remastered transition frame for inspection.
    era_transition: Option<f32>,
    era_transition_armed: bool,
    started: Option<std::time::Instant>,
}

/// `--camera x,y,z,yaw,pitch` (angles in degrees), as the viewer's overlay shows it.
fn parse_camera(s: &str) -> Option<render::FlyCamera> {
    let v: Vec<f32> = s.split(',').map(|p| p.trim().parse().ok()).collect::<Option<_>>()?;
    let [x, y, z, yaw, pitch] = v[..] else { return None };
    Some(render::FlyCamera::new(glam::Vec3::new(x, y, z), yaw.to_radians(), pitch.to_radians()))
}

struct App {
    settings: Settings,
    assets: assets::AssetHub,
    /// Fonts version the menus were last given.
    fonts_installed: Option<u64>,
    data: Result<GameData, String>,
    saves: save::SaveBank,
    menu: ui::Menu,
    /// A level shown in 3D, in front of the menu.
    view: Option<viewer::LevelView>,
    running: Option<Running>,
    dev: DevOptions,
    /// The cursor is captured for playing (raw mouse motion turns the camera).
    mouse_locked: bool,
    /// Cross-platform controller / gamepad manager (`gilrs`).
    gamepad: gamepad::GamepadManager,
    /// Controles táctiles (Android): cada dedo se convierte en entrada de mando.
    touch: touch::TouchState,
    touch_icons: Option<touch::Icons>,
    /// Timestamp of last gamepad poll for menu/nav repeat timing.
    last_pad_poll: Option<std::time::Instant>,
    /// Active gameplay cheats persisted across stage transitions (Pause → Cheats).
    cheats: r3_sim::Cheats,
    /// Ultra-lightweight rolling framerate counter HUD (`F3` anytime).
    fps: fps::FpsCounter,
    /// Frame-pacing deadline for FPS cap and automatic Main Menu frame cap.
    next_frame_deadline: Option<std::time::Instant>,
}

impl App {
    fn new() -> Self {
        let mut settings = Settings::load();
        let raw_args: Vec<String> = std::env::args().skip(1).collect();
        if let Some(pos) = raw_args.iter().position(|a| a == "--game-dir") {
            if let Some(p) = raw_args.get(pos + 1).filter(|s| !s.trim().is_empty()) {
                settings.game_dir = Some(std::path::PathBuf::from(p));
            }
        }
        // Prefer an explicit `R3_DATA` override if valid; otherwise auto-detect
        // when unset or when a previously saved path no longer exists (including
        // an installation placed directly alongside this executable).
        if let Some(env_dir) = std::env::var_os("R3_DATA").filter(|v| !v.is_empty()) {
            if let Ok(valid) = r3_data::install::validate_install(std::path::Path::new(&env_dir)) {
                settings.game_dir = Some(valid);
            }
        }
        let saved_valid = settings
            .game_dir
            .as_deref()
            .is_some_and(|p| r3_data::install::validate_install(p).is_ok());
        if !saved_valid {
            if let Some(detected) = r3_data::install::guess() {
                settings.game_dir = Some(detected);
            }
        }
        let data = open_data(&settings);
        let saves = save::SaveBank::load();
        let assets = assets::AssetHub::new(settings.rework());
        let mut menu = ui::Menu::new(&settings);
        let mut dev = DevOptions::default();
        let mut dev_update_banner: Option<String> = None;
        let mut view = None;
        let mut args = raw_args.into_iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--game-dir" => {
                    let _ = args.next();
                }
                "--screenshot" => dev.screenshot = args.next().map(Into::into),
                "--wait" => dev.wait = args.next().and_then(|s| s.parse().ok()),
                // `--page home|play|levels|textures|fonts|options|data`
                "--page" => {
                    let page = args.next().unwrap_or_default();
                    menu.open(&page, &data, &assets.current());
                }
                // after `--page textures`: `--select bonus` or `--select bonus/ball_water.gf`;
                // after `--page levels`: `--select wood_10`
                "--select" => menu.select(&args.next().unwrap_or_default()),
                // `--view wood_10`: show a level in 3D sandbox (never mutates campaign saves)
                "--view" => {
                    let name = args.next().unwrap_or_default();
                    match &data {
                        Ok(d) if d.levels.iter().any(|l| l.eq_ignore_ascii_case(&name)) => {
                            menu.open("levels", &data, &assets.current());
                            menu.select(&name);
                            let sandbox_save = saves.active().cloned().unwrap_or_default();
                            view = Some(viewer::LevelView::open_session(
                                &name,
                                d,
                                assets.current(),
                                sandbox_save,
                                viewer::PlaySession::Sandbox,
                                settings.language,
                            ));
                        }
                        Ok(_) => log::warn!("no level named {name}"),
                        Err(e) => log::warn!("{e}"),
                    }
                }
                // after `--view`: `--camera x,y,z,yaw,pitch`
                "--camera" => match args.next().as_deref().and_then(parse_camera) {
                    Some(camera) => match &mut view {
                        Some(v) => v.set_camera(camera),
                        None => log::warn!("--camera goes after --view"),
                    },
                    None => log::warn!("--camera wants x,y,z,yaw,pitch"),
                },
                // after `--view`: send a gust of wind over the camera
                "--gust" => match &mut view {
                    Some(v) => v.request_gust(),
                    None => log::warn!("--gust goes after --view"),
                },
                // after `--view`: play Rayman from where he starts, or (`--play-here`)
                // from the ground under the camera
                "--play" | "--play-here" => match &mut view {
                    Some(v) => v.request_play(arg == "--play-here"),
                    None => log::warn!("{arg} goes after --view"),
                },
                // after `--view`: open directly in interactive Photo Mode (`F2`)
                "--photo-mode" => match &mut view {
                    Some(v) => v.request_photo_mode(),
                    None => log::warn!("--photo-mode goes after --view"),
                },
                // after `--view`: open paused (optionally with Settings / Controls / Cheats or sample save toast)
                "--pause" | "--pause-saved" | "--pause-settings" | "--pause-controls" | "--pause-cheats" => match &mut view {
                    Some(v) => {
                        if arg == "--pause-cheats" {
                            v.request_pause_cheats();
                        } else {
                            v.request_pause(
                                arg == "--pause-settings" || arg == "--pause-controls",
                                arg == "--pause-saved",
                                if arg == "--pause-controls" { 2 } else { 0 },
                            );
                        }
                    }
                    None => log::warn!("{arg} goes after --view"),
                },
                // after `--view`: hold the stick while playing, `--stick 0,1` forward
                "--stick" => {
                    let stick = args.next().and_then(|s| {
                        let (x, y) = s.split_once(',')?;
                        Some([x.trim().parse().ok()?, y.trim().parse().ok()?])
                    });
                    match (&mut view, stick) {
                        (Some(v), Some(stick)) => v.hold_stick(stick),
                        (None, _) => log::warn!("--stick goes after --view"),
                        (_, None) => log::warn!("--stick wants x,y"),
                    }
                }
                // after `--view`: hold a button while playing, `--hold shoot`
                // (jump, shoot, strafe, crouch, walk/sneak, grimace; `shoot@6` from 6 s on),
                // or tap it once a second
                "--hold" | "--tap" => {
                    let name = args.next().unwrap_or_default();
                    match &mut view {
                        Some(v) => {
                            if !v.hold_button(&name, arg == "--tap") {
                                log::warn!("{arg} wants jump, shoot, strafe, crouch, walk/sneak or grimace");
                            }
                        }
                        None => log::warn!("{arg} goes after --view"),
                    }
                }
                // after `--view`: splash the water where the camera looks
                "--splash" => match &mut view {
                    Some(v) => v.request_splash(),
                    None => log::warn!("--splash goes after --view"),
                },
                // start directly in Classic 2003 or Remastered graphics mode (same as pressing F1 in-game)
                "--classic" => settings.display.classic_graphics = true,
                "--modern" => settings.display.classic_graphics = false,
                "--dlss" => {
                    if let Some(m) = args.next().as_deref().and_then(settings::DlssMode::from_cli) {
                        settings.display.dlss = m;
                    } else {
                        log::warn!("--dlss wants off|dlaa|quality|balanced|performance|ultra");
                    }
                }
                "--fps" => settings.display.show_fps = true,
                "--no-fps" => settings.display.show_fps = false,
                "--era-transition" => {
                    dev.era_transition = args.next().and_then(|s| s.parse::<f32>().ok()).map(|t| t.clamp(0.0, 1.0));
                }
                "--dev-update-banner" => {
                    dev_update_banner = args.next();
                }
                other => log::warn!("unknown option {other}"),
            }
        }
        if let Some(ver) = dev_update_banner {
            menu.simulate_update_banner(&ver);
        } else if dev.screenshot.is_none() && settings.updates.check_on_startup {
            menu.start_startup_update_check();
        }
        Self {
            settings,
            assets,
            fonts_installed: None,
            data,
            saves,
            menu,
            view,
            running: None,
            dev,
            mouse_locked: false,
            gamepad: gamepad::GamepadManager::new(),
            touch: touch::TouchState::default(),
            touch_icons: None,
            last_pad_poll: None,
            cheats: r3_sim::Cheats::default(),
            fps: fps::FpsCounter::new(),
            next_frame_deadline: None,
        }
    }

    fn apply_display(&mut self) {
        let Some(r) = &mut self.running else { return };
        r.gpu.set_vsync(self.settings.display.vsync);
        let want_fullscreen = self.settings.display.fullscreen;
        if r.window.fullscreen().is_some() != want_fullscreen {
            r.window.set_fullscreen(want_fullscreen.then_some(Fullscreen::Borderless(None)));
        }
        r.egui.set_zoom_factor(self.settings.display.ui_scale);
        r.renderer.set_dlss_mode(self.settings.display.dlss);
        r.renderer.set_quality(self.settings.display.quality);
        r.renderer.set_render_scale(self.settings.display.render_scale);
    }

    fn pace_frame(&mut self) {
        if self.settings.display.vsync || self.dev.screenshot.is_some() {
            self.next_frame_deadline = None;
            return;
        }
        // Automatically cap idle Main Menu at 120 FPS when VSync is off to avoid
        // 900+ FPS GPU coil whine & power draw while keeping menus snappy.
        let target_hz = if self.view.is_none() {
            Some(self.settings.display.fps_cap.limit_hz().map_or(120, |c| c.min(120)))
        } else {
            self.settings.display.fps_cap.limit_hz()
        };
        let Some(hz) = target_hz else {
            self.next_frame_deadline = None;
            return;
        };
        let frame_dur = std::time::Duration::from_secs_f64(1.0 / f64::from(hz));
        let now = std::time::Instant::now();
        if let Some(deadline) = self.next_frame_deadline {
            if deadline > now {
                let rem = deadline - now;
                if rem > std::time::Duration::from_micros(1500) {
                    std::thread::sleep(rem - std::time::Duration::from_micros(1200));
                }
                while std::time::Instant::now() < deadline {
                    std::hint::spin_loop();
                }
            }
            let after = std::time::Instant::now();
            self.next_frame_deadline = Some(if after > deadline + frame_dur { after + frame_dur } else { deadline + frame_dur });
        } else {
            self.next_frame_deadline = Some(now + frame_dur);
        }
    }

    fn redraw(&mut self, event_loop: &ActiveEventLoop) {
        self.pace_frame();
        let Some(r) = &mut self.running else { return };
        self.assets.refresh();
        let assets = self.assets.current();
        if self.fonts_installed != Some(assets.fonts_version) {
            ui::theme::install_fonts(&r.egui, &assets.fonts);
            self.fonts_installed = Some(assets.fonts_version);
        }
        if let Some(view) = &mut self.view {
            view.update(&r.gpu.device, &r.gpu.queue, &mut r.renderer, &assets, &self.settings.display, self.settings.audio, self.settings.language);
            if let Some((slot, state)) = view.take_saved_sync() {
                if slot < save::SLOT_COUNT {
                    self.saves.slots[slot] = Some(state);
                }
            }
            if let Some(qs_meta) = view.take_quicksave_sync() {
                self.saves.quicksave = Some(qs_meta);
            }
            view.sync_quicksave_if_needed(&r.gpu.device, &r.gpu.queue);
        }
        let now_frame = std::time::Instant::now();
        self.fps.tick(now_frame);
        let pad_dt = self.last_pad_poll.map_or(1.0 / 60.0, |t| (now_frame - t).as_secs_f32()).min(0.1);
        self.last_pad_poll = Some(now_frame);
        let pad = self.gamepad.poll(pad_dt, &self.settings.controller);
        let controller_name = self.gamepad.connected_name().map(str::to_owned);
        if self.touch_icons.is_none() {
            self.touch_icons = Some(touch::Icons::load(&r.egui));
        }
        let screen = {
            let sf = r.window.scale_factor() as f32;
            let s = r.window.inner_size();
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(s.width as f32 / sf, s.height as f32 / sf))
        };
        // Los controles táctiles solo existen en partida y sin mando conectado.
        let touch_on = cfg!(target_os = "android")
            && controller_name.is_none()
            && self.view.as_ref().is_some_and(|v| v.gameplay_active());
        let mut pad = pad;
        self.touch.frame(screen, touch_on, &mut pad);

        let raw_input = r.egui_input.take_egui_input(&r.window);
        let mut actions = Vec::new();
        let mut view_action = None;
        let mut view_settings_changed = false;
        let mut fps_toggled = false;
        let dlss_available = r.renderer.dlss_available();
        let active_dlss = r.renderer.active_dlss_mode(self.settings.display.effective_modern());
        let (settings, data, saves, menu, view, fps, touch_state, touch_icons) =
            (&mut self.settings, &self.data, &self.saves, &mut self.menu, &mut self.view, &mut self.fps, &self.touch, &self.touch_icons);
        let mut output = r.egui.run_ui(raw_input, |ui| {
            if ui.input(|i| i.key_pressed(egui::Key::F3) && !i.modifiers.shift) {
                settings.display.show_fps = !settings.display.show_fps;
                fps_toggled = true;
            }
            match view {
                Some(view) => {
                    let (act, changed) = view.ui(ui, settings, dlss_available, pad, controller_name.as_deref());
                    view_action = act;
                    view_settings_changed = changed;
                }
                None => actions = menu.show(ui, settings, data, &assets, saves, dlss_available, pad, controller_name.as_deref()),
            }
            let hide_fps = view.as_ref().is_some_and(|v| v.hide_global_hud());
            if settings.display.show_fps && !hide_fps {
                fps.draw(ui.ctx(), now_frame, active_dlss);
            }
            if let (true, Some(icons)) = (touch_on, touch_icons.as_ref()) {
                touch_state.draw(ui.painter(), icons, screen);
            }
        });
        if fps_toggled {
            self.settings.save();
        }
        if let Some(view) = &mut self.view {
            self.cheats = view.cheats();
            if view.is_paused() {
                self.gamepad.stop_rumble();
            } else if let Some(pulse) = view.take_rumble() {
                self.gamepad.rumble(pulse, &self.settings.controller);
            }
            if let Some((slot, state)) = view.take_saved_sync() {
                if slot < save::SLOT_COUNT {
                    self.saves.slots[slot] = Some(state);
                }
            }
            if let Some(qs_meta) = view.take_quicksave_sync() {
                self.saves.quicksave = Some(qs_meta);
            }
            view.sync_quicksave_if_needed(&r.gpu.device, &r.gpu.queue);
        } else {
            self.gamepad.stop_rumble();
        }
        if view_settings_changed {
            self.settings.save();
            r.gpu.set_vsync(self.settings.display.vsync);
            let want_fullscreen = self.settings.display.fullscreen;
            if r.window.fullscreen().is_some() != want_fullscreen {
                r.window.set_fullscreen(want_fullscreen.then_some(Fullscreen::Borderless(None)));
            }
            r.egui.set_zoom_factor(self.settings.display.ui_scale);
            r.renderer.set_dlss_mode(self.settings.display.dlss);
            r.renderer.set_quality(self.settings.display.quality);
            r.renderer.set_render_scale(self.settings.display.render_scale);
            if let Some(view) = &mut self.view {
                let want_modern = self.settings.display.effective_modern();
                let was_modern = view.scene().map(|s| s.modern());
                if was_modern == Some(!want_modern) {
                    let size = (r.gpu.config.width, r.gpu.config.height);
                    let camera = view.camera_uniform(size.0 as f32 / size.1.max(1) as f32);
                    let water_input = view.water_input();
                    let overrides = view.post_overrides();
                    if let Some(scene) = view.scene() {
                        r.renderer.capture_era_snapshot(
                            &r.gpu.device,
                            &r.gpu.queue,
                            size,
                            scene,
                            &camera,
                            &water_input,
                            overrides,
                            want_modern,
                            None,
                        );
                    }
                }
                view.sync_display(&r.gpu.device, &r.gpu.queue, &mut r.renderer, &self.settings.display);
            }
        }
        // Optional deterministic dev transition capture (`--era-transition <0..1>`): once the
        // scene finishes loading, snapshot the opposite era and lock transition progress at `t`.
        if let Some(fixed_t) = self.dev.era_transition {
            if !self.dev.era_transition_armed {
                if let Some(view) = &mut self.view {
                    if view.scene().is_some() {
                        let size = (r.gpu.config.width, r.gpu.config.height);
                        let target_modern = self.settings.display.effective_modern();
                        let mut prev_display = self.settings.display.clone();
                        prev_display.classic_graphics = target_modern;
                        if target_modern {
                            prev_display.modern_materials = false;
                        } else {
                            prev_display.classic_graphics = false;
                            prev_display.modern_materials = true;
                        }
                        view.sync_display(&r.gpu.device, &r.gpu.queue, &mut r.renderer, &prev_display);
                        let camera = view.camera_uniform(size.0 as f32 / size.1.max(1) as f32);
                        let water_input = view.water_input();
                        let overrides = view.post_overrides();
                        if let Some(scene) = view.scene() {
                            r.renderer.capture_era_snapshot(
                                &r.gpu.device,
                                &r.gpu.queue,
                                size,
                                scene,
                                &camera,
                                &water_input,
                                overrides,
                                target_modern,
                                Some(fixed_t),
                            );
                        }
                        view.sync_display(&r.gpu.device, &r.gpu.queue, &mut r.renderer, &self.settings.display);
                        self.dev.era_transition_armed = true;
                    }
                }
            }
        }
        r.egui_input.handle_platform_output(&r.window, output.platform_output);
        let primitives = r.egui.tessellate(output.shapes, output.pixels_per_point);

        for (id, deltas) in output.textures_delta.set.drain() {
            for delta in deltas {
                r.egui_renderer.update_texture(&r.gpu.device, &r.gpu.queue, id, &delta);
            }
        }
        let phys = r.window.inner_size();
        if phys.width == 0 || phys.height == 0 {
            return;
        }
        if let gpu::Frame::Ready(frame) = r.gpu.acquire() {
            let started = *self.dev.started.get_or_insert_with(std::time::Instant::now);
            let dev_shot_due = self
                .dev
                .screenshot
                .as_ref()
                .filter(|_| started.elapsed().as_secs_f64() >= self.dev.wait.unwrap_or(2.0))
                .cloned();
            let photo_capture = self.view.as_mut().and_then(|v| v.take_photo_capture());
            let surface_can_copy = frame.texture.usage().contains(wgpu::TextureUsages::COPY_SRC);
            let need_offscreen_capture = !surface_can_copy && (photo_capture.is_some() || dev_shot_due.is_some());

            let target = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = r.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [r.gpu.config.width, r.gpu.config.height],
                pixels_per_point: output.pixels_per_point,
            };
            let extra = r.egui_renderer.update_buffers(&r.gpu.device, &r.gpu.queue, &mut encoder, &primitives, &screen);
            let size = (r.gpu.config.width, r.gpu.config.height);
            let water_input = self.view.as_mut().map(|v| v.water_input()).unwrap_or_default();
            let scene = self.view.as_ref().and_then(|v| Some((v, v.scene()?)));
            let mut render_cmds = Vec::new();
            if let Some((view, scene)) = scene {
                let camera = view.camera_uniform(size.0 as f32 / size.1.max(1) as f32);
                let overrides = view.post_overrides();
                render_cmds = r.renderer.draw(&r.gpu.device, &r.gpu.queue, &mut encoder, &target, size, scene, &camera, &water_input, overrides);
            }
            // the UI goes over the level, when one was drawn
            let load = if scene.is_some() { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::BLACK) };
            {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ui"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let mut pass = pass.forget_lifetime();
                r.egui_renderer.render(&mut pass, &primitives, &screen);
            }
            // When the swapchain does not support `COPY_SRC` (some DX12/Wayland/Metal configs),
            // render an identical offscreen `COPY_SRC` copy so Photo Mode (`F12`) still works.
            let offscreen_tex = if need_offscreen_capture {
                let tex = r.gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("offscreen capture"),
                    size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: r.gpu.config.format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let off_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                if let Some((view, scene)) = scene {
                    let camera = view.camera_uniform(size.0 as f32 / size.1.max(1) as f32);
                    let overrides = view.post_overrides();
                    let extra_cap = r.renderer.draw(&r.gpu.device, &r.gpu.queue, &mut encoder, &off_view, size, scene, &camera, &water_input, overrides);
                    render_cmds.extend(extra_cap);
                }
                {
                    let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ui capture"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &off_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    let mut pass = pass.forget_lifetime();
                    r.egui_renderer.render(&mut pass, &primitives, &screen);
                }
                Some(tex)
            } else {
                None
            };
            r.gpu.queue.submit(extra.into_iter().chain(render_cmds).chain([encoder.finish()]));
            let capture_src = offscreen_tex.as_ref().unwrap_or(&frame.texture);
            if let Some(path) = photo_capture {
                match capture::save_png(&r.gpu.device, &r.gpu.queue, capture_src, &path) {
                    Ok(()) => {
                        let msg = format!("Saved {}", path.display());
                        log::info!("{msg}");
                        if let Some(v) = &mut self.view {
                            v.note_photo_saved(msg);
                        }
                    }
                    Err(e) => {
                        log::error!("photo screenshot: {e}");
                        if let Some(v) = &mut self.view {
                            v.note_photo_saved(format!("Save failed: {e}"));
                        }
                    }
                }
            }
            if let Some(path) = dev_shot_due.as_ref() {
                match capture::save_bmp(&r.gpu.device, &r.gpu.queue, capture_src, path) {
                    Ok(()) => log::info!("screenshot saved to {}", path.display()),
                    Err(e) => log::error!("screenshot: {e}"),
                }
                event_loop.exit();
            }
            r.window.pre_present_notify();
            r.gpu.queue.present(frame);
        }
        for id in output.textures_delta.free.drain() {
            r.egui_renderer.free_texture(&id);
        }
        let repaint = output.viewport_output.get(&egui::ViewportId::ROOT).map(|v| v.repaint_delay);
        if repaint.is_some_and(|d| d.is_zero()) || self.dev.screenshot.is_some() || r.renderer.era_transition_active() {
            r.window.request_redraw();
        } else if let Some(d) = repaint.filter(|d| *d < std::time::Duration::from_secs(10)) {
            event_loop.set_control_flow(winit::event_loop::ControlFlow::wait_duration(d));
        }

        match view_action {
            Some(viewer::ViewAction::Close { save: latest_save }) => {
                if let Some((slot, s)) = latest_save {
                    self.saves.save_slot(slot, s);
                }
                self.saves.refresh_quicksave();
                if let Some(r) = &mut self.running {
                    r.renderer.cancel_era_transition();
                    r.renderer.reset_dlss();
                }
                self.view = None;
            }
            Some(viewer::ViewAction::LoadQuicksave) => {
                if let Some(r) = &mut self.running {
                    r.renderer.cancel_era_transition();
                    r.renderer.reset_dlss();
                }
                if let (Ok(d), Some(qs)) = (&self.data, save::load_quicksave()) {
                    if let Some(slot) = qs.meta.slot {
                        if slot < save::SLOT_COUNT {
                            self.saves.select_slot(slot);
                        }
                    }
                    let mut next = viewer::LevelView::open_quicksave(qs, d, assets.clone(), self.settings.language);
                    next.set_cheats(self.cheats);
                    self.view = Some(next);
                }
            }
            Some(viewer::ViewAction::ChangeLevel { name, play, save: next_save, session }) => {
                if let viewer::PlaySession::Campaign { slot, .. } = session {
                    self.saves.save_slot(slot, next_save.clone());
                }
                if let Some(r) = &mut self.running {
                    r.renderer.cancel_era_transition();
                    r.renderer.reset_dlss();
                }
                if let Ok(d) = &self.data {
                    let mut next = viewer::LevelView::open_session(&name, d, assets.clone(), next_save, session, self.settings.language);
                    next.set_cheats(self.cheats);
                    if play {
                        next.request_play(false);
                    }
                    self.view = Some(next);
                }
            }
            None => {}
        }
        let lock = self.view.as_ref().is_some_and(|v| v.wants_mouse_lock());
        if lock != self.mouse_locked {
            if let Some(r) = &self.running {
                let grabbed = if lock {
                    r.window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| r.window.set_cursor_grab(CursorGrabMode::Confined))
                } else {
                    r.window.set_cursor_grab(CursorGrabMode::None)
                };
                if let Err(e) = grabbed {
                    log::warn!("cursor capture: {e}");
                }
                r.window.set_cursor_visible(!lock);
            }
            self.mouse_locked = lock;
        }
        for action in actions {
            match action {
                ui::Action::Quit => event_loop.exit(),
                ui::Action::ViewLevel(name) => {
                    if let Some(r) = &mut self.running {
                        r.renderer.cancel_era_transition();
                        r.renderer.reset_dlss();
                    }
                    if let Ok(d) = &self.data {
                        let sandbox_save = self.saves.active().cloned().unwrap_or_default();
                        let mut v = viewer::LevelView::open_session(
                            &name,
                            d,
                            assets.clone(),
                            sandbox_save,
                            viewer::PlaySession::Sandbox,
                            self.settings.language,
                        );
                        v.set_cheats(self.cheats);
                        self.view = Some(v);
                    }
                }
                ui::Action::SelectSlot(slot) => {
                    self.saves.select_slot(slot);
                }
                ui::Action::DeleteSlot(slot) => {
                    self.saves.delete_slot(slot);
                }
                ui::Action::NewCampaign { slot } => {
                    if let Some(r) = &mut self.running {
                        r.renderer.cancel_era_transition();
                        r.renderer.reset_dlss();
                    }
                    if let Ok(d) = &self.data {
                        let fresh = self.saves.start_new_campaign(slot);
                        let start = if d.levels.iter().any(|l| l.eq_ignore_ascii_case(r3_sim::campaign::CAMPAIGN_START_LEVEL)) {
                            r3_sim::campaign::CAMPAIGN_START_LEVEL
                        } else {
                            d.levels.first().map(String::as_str).unwrap_or("wood_11")
                        };
                        let mut v = viewer::LevelView::open_session(
                            start,
                            d,
                            assets.clone(),
                            fresh,
                            viewer::PlaySession::Campaign { slot, revisit_env: 0 },
                            self.settings.language,
                        );
                        v.set_cheats(self.cheats);
                        v.request_play(false);
                        self.view = Some(v);
                    }
                }
                ui::Action::LoadQuicksave => {
                    if let Some(r) = &mut self.running {
                        r.renderer.cancel_era_transition();
                        r.renderer.reset_dlss();
                    }
                    if let (Ok(d), Some(qs)) = (&self.data, save::load_quicksave()) {
                        if let Some(slot) = qs.meta.slot {
                            if slot < save::SLOT_COUNT {
                                self.saves.select_slot(slot);
                            }
                        }
                        let mut v = viewer::LevelView::open_quicksave(qs, d, assets.clone(), self.settings.language);
                        v.set_cheats(self.cheats);
                        self.view = Some(v);
                    }
                }
                ui::Action::ContinueCampaign { slot } => {
                    if let Some(r) = &mut self.running {
                        r.renderer.cancel_era_transition();
                        r.renderer.reset_dlss();
                    }
                    if let Ok(d) = &self.data {
                        self.saves.select_slot(slot);
                        let state = self
                            .saves
                            .slot(slot)
                            .cloned()
                            .unwrap_or_else(|| self.saves.start_new_campaign(slot));
                        let cont = state.continue_level();
                        let target = d
                            .levels
                            .iter()
                            .find(|l| l.eq_ignore_ascii_case(&cont))
                            .cloned()
                            .unwrap_or_else(|| r3_sim::campaign::CAMPAIGN_START_LEVEL.to_owned());
                        let mut v = viewer::LevelView::open_session(
                            &target,
                            d,
                            assets.clone(),
                            state,
                            viewer::PlaySession::Campaign { slot, revisit_env: 0 },
                            self.settings.language,
                        );
                        v.set_cheats(self.cheats);
                        v.request_play(false);
                        self.view = Some(v);
                    }
                }
                ui::Action::PlayCampaignStage { slot, level, revisit } => {
                    if let Some(r) = &mut self.running {
                        r.renderer.cancel_era_transition();
                        r.renderer.reset_dlss();
                    }
                    if let Ok(d) = &self.data {
                        self.saves.select_slot(slot);
                        if let Some(real) = d.levels.iter().find(|l| l.eq_ignore_ascii_case(&level)).cloned() {
                            let state = self
                                .saves
                                .slot(slot)
                                .cloned()
                                .unwrap_or_else(|| self.saves.start_new_campaign(slot));
                            let revisit_env = if revisit {
                                r3_sim::campaign::find_stage(&real).map_or(0, |(_, w, _)| i32::from(w.env))
                            } else {
                                0
                            };
                            let mut v = viewer::LevelView::open_session(
                                &real,
                                d,
                                assets.clone(),
                                state,
                                viewer::PlaySession::Campaign { slot, revisit_env },
                                self.settings.language,
                            );
                            v.set_cheats(self.cheats);
                            v.request_play(false);
                            self.view = Some(v);
                        }
                    }
                }
                ui::Action::SettingsChanged => {
                    self.settings.save();
                    self.apply_display();
                }
                ui::Action::ReloadData => {
                    self.settings.save();
                    self.data = open_data(&self.settings);
                    self.assets = assets::AssetHub::new(self.settings.rework());
                    self.fonts_installed = None;
                    self.view = None;
                    self.menu.data_changed();
                }
                ui::Action::RestartAfterUpdate(exe_path) => {
                    self.settings.save();
                    match updater::relaunch_updated(&exe_path) {
                        Ok(()) => event_loop.exit(),
                        Err(e) => {
                            log::error!("update relaunch failed: {e}");
                            self.menu.note_relaunch_failed(e);
                        }
                    }
                }
            }
        }
    }
}

fn open_data(settings: &Settings) -> Result<GameData, String> {
    match &settings.game_dir {
        Some(dir) => GameData::open(dir),
        None => Err("No installed copy of Rayman 3 was detected automatically.".into()),
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        // Fit initial window cleanly inside the primary display's logical work area so
        // 1080p@150% laptops, 13" MacBooks, 1366×768 screens, and Steam Deck never overflow.
        let (init_w, init_h) = event_loop
            .primary_monitor()
            .or_else(|| event_loop.available_monitors().next())
            .map(|m| {
                let sf = m.scale_factor().max(1.0);
                let sz = m.size();
                let lw = (sz.width as f64 / sf) * 0.88;
                let lh = (sz.height as f64 / sf) * 0.84;
                (lw.clamp(800.0, 1600.0), lh.clamp(480.0, 900.0))
            })
            .unwrap_or((1280.0, 720.0));
        let mut attrs = Window::default_attributes()
            .with_title("Remaster Havoc")
            .with_inner_size(winit::dpi::LogicalSize::new(init_w, init_h))
            .with_min_inner_size(winit::dpi::LogicalSize::new(800.0, 480.0));
        if let Some(icon) = load_window_icon() {
            attrs = attrs.with_window_icon(Some(icon));
        }
        if self.settings.display.fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                logging::show_fatal_error("Remaster Havoc — Window Error", &format!("Could not open a window:\n{e}"));
                event_loop.exit();
                return;
            }
        };
        let gpu = match gpu::Gpu::new(window.clone(), self.settings.display.vsync) {
            Ok(g) => g,
            Err(e) => {
                logging::show_fatal_error(
                    "Remaster Havoc — Graphics Error",
                    &format!("Could not initialize a Vulkan / DirectX 12 / Metal GPU device:\n{e}"),
                );
                event_loop.exit();
                return;
            }
        };
        let egui = egui::Context::default();
        ui::theme::install_style(&egui);
        egui.set_zoom_factor(self.settings.display.ui_scale);
        let egui_input = egui_winit::State::new(
            egui.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.device.limits().max_texture_dimension_2d as usize),
        );
        let egui_renderer = egui_wgpu::Renderer::new(&gpu.device, gpu.config.format, egui_wgpu::RendererOptions::default());
        let mut renderer = render::Renderer::new(&gpu.device, gpu.config.format);
        renderer.set_dlss_mode(self.settings.display.dlss);
        renderer.set_quality(self.settings.display.quality);
        renderer.set_render_scale(self.settings.display.render_scale);
        self.running = Some(Running { renderer, egui_renderer, egui_input, egui, gpu, window });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(r) = &mut self.running else { return };
        let response = r.egui_input.on_window_event(&r.window, &event);
        match event {
            WindowEvent::CloseRequested => {
                if let Some((slot, state)) = self.view.as_mut().and_then(|v| v.flush_campaign_save()) {
                    self.saves.save_slot(slot, state);
                }
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                r.gpu.resize(size.width, size.height);
                r.window.request_redraw();
            }
            WindowEvent::Focused(false) => {
                // Release cursor lock cleanly on Alt+Tab so refocus re-acquires it reliably across OSes.
                if self.mouse_locked {
                    let _ = r.window.set_cursor_grab(CursorGrabMode::None);
                    r.window.set_cursor_visible(true);
                    self.mouse_locked = false;
                }
            }
            WindowEvent::Touch(t) => {
                let sf = r.window.scale_factor() as f32;
                let pos = egui::Pos2::new(t.location.x as f32 / sf, t.location.y as f32 / sf);
                self.touch.on_touch(t.id, t.phase, pos);
            }
            WindowEvent::RedrawRequested => self.redraw(event_loop),
            _ => {
                if response.repaint {
                    r.window.request_redraw();
                }
            }
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        // raw mouse motion, for the camera while playing
        if let (DeviceEvent::MouseMotion { delta }, true) = (event, self.mouse_locked) {
            if let Some(view) = &mut self.view {
                view.mouse_motion(delta.0 as f32, delta.1 as f32, self.settings.mouse);
            }
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // release the window, surface and clipboard while the display connection
        // is still open; dropping them after the event loop crashes on Wayland
        self.running = None;
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // redraw when a requested repaint delay has passed
        if let Some(r) = &self.running {
            r.window.request_redraw();
        }
    }
}

pub fn desktop_main() {
    logging::init();
    updater::cleanup_previous_binary();
    // Headless CLI utility: `--export-meshes <level|all>` exports deduplicated
    // CPA character/prop & static meshes as `.obj` into `rework/meshes/exported/`
    // for automated batch remeshing (`tools/batch_rework_meshes.py`) and exits.
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(pos) = raw_args.iter().position(|a| a == "--export-meshes") {
        let target = raw_args.get(pos + 1).map(String::as_str).unwrap_or("all");
        let mut settings = Settings::load();
        if settings.game_dir.is_none() {
            settings.game_dir = r3_data::install::guess();
        }
        let data = match open_data(&settings) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("export-meshes failed: {e}");
                std::process::exit(1);
            }
        };
        let rework = settings.rework();
        match rework_mesh::export_level_meshes(&data, &rework, target) {
            Ok(rep) => {
                println!(
                    "exported meshes ({target}): {} level(s), {} written, {} kept, {} failed -> {}",
                    rep.levels,
                    rep.written,
                    rep.kept,
                    rep.failed.len(),
                    rework.meshes_dir().join("exported").display()
                );
                for err in &rep.failed {
                    eprintln!("  warning: {err}");
                }
                return;
            }
            Err(e) => {
                eprintln!("export-meshes failed: {e}");
                std::process::exit(1);
            }
        }
    }
    if let Some(pos) = raw_args.iter().position(|a| a == "--bench") {
        let frames: usize = raw_args.get(pos + 1).and_then(|s| s.parse().ok()).unwrap_or(100);
        let level_name = raw_args
            .iter()
            .position(|a| a == "--view")
            .and_then(|i| raw_args.get(i + 1))
            .map(String::as_str)
            .unwrap_or("moor_60");
        let cam_override = raw_args
            .iter()
            .position(|a| a == "--camera")
            .and_then(|i| raw_args.get(i + 1))
            .and_then(|s| parse_camera(s));
        let size = raw_args
            .iter()
            .position(|a| a == "--size")
            .and_then(|i| raw_args.get(i + 1))
            .and_then(|s| s.split_once('x'))
            .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
            .unwrap_or((1920, 1080));
        let modern = !raw_args.iter().any(|a| a == "--classic");
        let dlss_mode = raw_args
            .iter()
            .position(|a| a == "--dlss")
            .and_then(|i| raw_args.get(i + 1))
            .and_then(|s| settings::DlssMode::from_cli(s))
            .unwrap_or(settings::DlssMode::Off);
        let screenshot_path = raw_args
            .iter()
            .position(|a| a == "--screenshot")
            .and_then(|i| raw_args.get(i + 1))
            .map(std::path::PathBuf::from);
        let era_transition = raw_args
            .iter()
            .position(|a| a == "--era-transition")
            .and_then(|i| raw_args.get(i + 1))
            .and_then(|s| s.parse::<f32>().ok())
            .map(|t| t.clamp(0.0, 1.0));
        let mut settings = Settings::load();
        if settings.game_dir.is_none() {
            settings.game_dir = r3_data::install::guess();
        }
        let data = match open_data(&settings) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("bench failed: {e}");
                std::process::exit(1);
            }
        };
        if let Err(e) = bench::run(
            &settings,
            &data,
            level_name,
            cam_override,
            size,
            frames,
            modern,
            dlss_mode,
            screenshot_path.as_deref(),
            era_transition,
        ) {
            eprintln!("bench failed: {e}");
            std::process::exit(1);
        }
        return;
    }
    if !raw_args.iter().any(|a| a == "--screenshot") {
        logging::enable_error_dialogs();
    }
    let event_loop = match EventLoop::new() {
        Ok(l) => l,
        Err(e) => {
            logging::show_fatal_error("Remaster Havoc — Startup Error", &format!("Could not create window event loop:\n{e}"));
            std::process::exit(1);
        }
    };
    let mut app = App::new();
    if let Err(e) = event_loop.run_app(&mut app) {
        logging::show_fatal_error("Remaster Havoc — Runtime Error", &format!("{e}"));
        std::process::exit(1);
    }
}

/// Decodes the embedded 256×256 RGBA PNG app icon for native window & taskbar display.
fn load_window_icon() -> Option<winit::window::Icon> {
    const ICON_PNG: &[u8] = include_bytes!("../assets/icon.png");
    let mut decoder = png::Decoder::new(std::io::Cursor::new(ICON_PNG));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgb => buf[..info.buffer_size()]
            .chunks_exact(3)
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        _ => return None,
    };
    winit::window::Icon::from_rgba(rgba, info.width, info.height).ok()
}

/// Android entry point: NativeActivity loads `libremaster_havoc.so` and calls this.
/// The engine reads its game data via `R3_DATA` and writes settings, saves and logs
/// through `HOME` / `XDG_*` (the `dirs` crate), so those are pointed at the app's
/// own storage before anything else runs.
#[cfg(target_os = "android")]
#[no_mangle]
pub fn android_main(app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    if let Some(internal) = app.internal_data_path() {
        let _ = std::fs::create_dir_all(&internal);
        std::env::set_var("HOME", &internal);
        std::env::set_var("XDG_CONFIG_HOME", internal.join("config"));
        std::env::set_var("XDG_DATA_HOME", internal.join("data"));
    }
    // SetupActivity deja aquí la carpeta de librerías nativas (donde está ffmpeg).
    if let Some(internal) = app.internal_data_path() {
        if let Ok(dir) = std::fs::read_to_string(internal.join("tools_dir.txt")) {
            std::env::set_var("R3_TOOLS_DIR", dir.trim());
        }
    }
    if let Some(external) = app.external_data_path() {
        // The player copies their PC `Gamedatabin` folder into `<external>/Rayman3/`.
        std::env::set_var("R3_DATA", external.join("Rayman3"));
    }
    // Logs go to logcat (`adb logcat -s RaymanHavoc`), no root or run-as needed.
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("RaymanHavoc"),
    );
    std::panic::set_hook(Box::new(|info| log::error!("panic: {info}")));
    log::info!("android_main: R3_DATA={:?}", std::env::var_os("R3_DATA"));

    let event_loop = match EventLoop::builder().with_android_app(app).build() {
        Ok(l) => l,
        Err(e) => {
            log::error!("could not create the Android event loop: {e}");
            return;
        }
    };
    let mut app = App::new();
    if let Err(e) = event_loop.run_app(&mut app) {
        log::error!("runtime error: {e}");
    }
}
