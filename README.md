# Rayman-3-Android-

Port Android de *Rayman 3: Hoodlum Havoc* (PC), basado en el motor Rust **Remaster Havoc** (v1.2.1, MIT, JaChriCaeTob).

## Estado

- [x] Motor base importado (`crates/`), `cargo check --workspace --all-targets` pasa en host Linux.
- [x] Entrada Android (`android_main`, winit/android-activity) y APK en CI (NativeActivity).
- [x] Importador de la copia del jugador: pantalla inicial que elige el .zip y lo descomprime (con guardia zip-slip).
- [ ] Probar el APK en un teléfono (todavía no verificado en dispositivo).
- [ ] Ultrawide sin estirar (aspect fit con barras, HUD escalado).
- [ ] Touch editable (tamaño, opacidad, posición) y menús táctiles con el dedo.
- [ ] Mandos (gamepad por eventos de Android), ocultar touch con mando, remapeo.
- [x] Workflow de GitHub Actions: `cargo ndk` + APK (`android.yml`).

## Notas técnicas

- `gilrs` no tiene backend Android: los mandos llegarán por los eventos de la actividad.
- `ash` (Vulkan directo) solo se compila en Linux y Windows; en Android wgpu usa Vulkan/GLES.
- El actualizador automático (`updater.rs`) no se usa en Android.
- Los `.bik` (vídeos) necesitan `ffmpeg`, que no existe en Android: pendiente de decidir.
- Los datos del juego no se incluyen: el jugador importa su propia copia de Rayman 3 PC.

## Créditos

Motor: [Remaster Havoc](https://github.com/JaChriCaeTob/remaster-havoc) (MIT, ver `LICENSE` y `THIRD_PARTY_LICENSES.txt`). El README original está en `UPSTREAM_README.md`.
