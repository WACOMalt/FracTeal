//! Display-cutout safe insets, read from the Java view hierarchy over JNI.
//!
//! The window draws behind the camera cutout (`windowLayoutInDisplayCutoutMode
//! = shortEdges`), so the fractal fills the whole screen. Only the UI is moved
//! clear of the cutout, using these insets.

use jni::objects::JObject;
use jni::refs::Reference;
use jni::vm::JavaVM;
use jni::{jni_sig, jni_str};
use std::sync::OnceLock;
use winit::platform::android::activity::AndroidApp;

static APP: OnceLock<AndroidApp> = OnceLock::new();

/// Called once from `android_main`.
pub fn init(app: &AndroidApp) {
    let _ = APP.set(app.clone());
}

/// Safe insets `[left, top, right, bottom]` in physical pixels, or `None`
/// when the window is not attached yet or the query failed.
pub fn cutout_insets() -> Option<[f32; 4]> {
    let app = APP.get()?;
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr().cast()) };
    let res = vm.with_local_frame(16, |env| -> jni::errors::Result<Option<[f32; 4]>> {
        // The activity pointer is a global reference owned by android-activity;
        // JObject has no Drop, so wrapping it does not release it.
        let activity = unsafe { JObject::from_raw(env, app.activity_as_ptr() as jni::sys::jobject) };
        let window = env
            .call_method(&activity, jni_str!("getWindow"), jni_sig!(() -> android.view.Window), &[])?
            .l()?;
        if window.is_null() {
            return Ok(None);
        }
        let decor = env
            .call_method(&window, jni_str!("getDecorView"), jni_sig!(() -> android.view.View), &[])?
            .l()?;
        if decor.is_null() {
            return Ok(None);
        }
        let insets = env
            .call_method(&decor, jni_str!("getRootWindowInsets"), jni_sig!(() -> android.view.WindowInsets), &[])?
            .l()?;
        if insets.is_null() {
            return Ok(None);
        }
        let cutout = env
            .call_method(&insets, jni_str!("getDisplayCutout"), jni_sig!(() -> android.view.DisplayCutout), &[])?
            .l()?;
        if cutout.is_null() {
            return Ok(Some([0.0; 4]));
        }
        let l = env.call_method(&cutout, jni_str!("getSafeInsetLeft"), jni_sig!(() -> int), &[])?.i()?;
        let t = env.call_method(&cutout, jni_str!("getSafeInsetTop"), jni_sig!(() -> int), &[])?.i()?;
        let r = env.call_method(&cutout, jni_str!("getSafeInsetRight"), jni_sig!(() -> int), &[])?.i()?;
        let b = env.call_method(&cutout, jni_str!("getSafeInsetBottom"), jni_sig!(() -> int), &[])?.i()?;
        Ok(Some([l as f32, t as f32, r as f32, b as f32]))
    });
    match res {
        Ok(v) => v,
        Err(e) => {
            let _ = vm.with_local_frame(4, |env| -> jni::errors::Result<()> {
                if env.exception_check() {
                    env.exception_clear();
                }
                Ok(())
            });
            log::warn!("cutout inset query failed: {e}");
            None
        }
    }
}
