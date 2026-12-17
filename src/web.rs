//! Browser entry point (WebAssembly). wgpu uses WebGPU when the browser has
//! it and falls back to WebGL2. Add `?backend=webgl` or `?backend=webgpu` to
//! the page URL to choose one.

use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);
    wasm_bindgen_futures::spawn_local(async {
        if let Err(e) = run().await {
            log::error!("FracTeal failed to start: {e:?}");
            show_error(&format!("{e:?}"));
        }
    });
}

fn query_backend() -> Option<String> {
    let search = web_sys::window()?.location().search().ok()?;
    let params = web_sys::UrlSearchParams::new_with_str(&search).ok()?;
    params.get("backend")
}

async fn run() -> Result<(), JsValue> {
    let document = web_sys::window().ok_or("no window")?.document().ok_or("no document")?;
    let canvas = document
        .get_element_by_id("fracteal_canvas")
        .ok_or("no #fracteal_canvas")?
        .dyn_into::<web_sys::HtmlCanvasElement>()?;

    let mut wgpu_options = crate::app::wgpu_configuration();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut wgpu_options.wgpu_setup {
        match query_backend().as_deref() {
            Some("webgl") | Some("gl") => c.instance_descriptor.backends = wgpu::Backends::GL,
            Some("webgpu") => c.instance_descriptor.backends = wgpu::Backends::BROWSER_WEBGPU,
            _ => {}
        }
    }
    let options = eframe::WebOptions { wgpu_options, ..Default::default() };
    eframe::WebRunner::new()
        .start(
            canvas,
            options,
            Box::new(|cc| {
                let scenes = crate::scenes::Store::new("scenes".into());
                hide_loading();
                Ok(Box::new(crate::app::App::new(cc, crate::app::PhotoSink::Download, Some(scenes))))
            }),
        )
        .await
}

fn hide_loading() {
    if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("loading")) {
        el.remove();
    }
}

fn show_error(msg: &str) {
    if let Some(el) = web_sys::window().and_then(|w| w.document()).and_then(|d| d.get_element_by_id("loading")) {
        el.set_inner_html(&format!(
            "<p>FracTeal could not start.</p><p class=\"err\">{}</p>\
             <p>It needs a browser with WebGPU or WebGL2.</p>",
            msg.replace('&', "&amp;").replace('<', "&lt;")
        ));
    }
}

/// Saves `bytes` as a file through the browser's download.
pub fn download(name: &str, bytes: &[u8], mime: &str) {
    let r = (|| -> Result<(), JsValue> {
        let array = js_sys::Uint8Array::from(bytes);
        let parts = js_sys::Array::of1(&array);
        let opts = web_sys::BlobPropertyBag::new();
        opts.set_type(mime);
        let blob = web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &opts)?;
        let url = web_sys::Url::create_object_url_with_blob(&blob)?;
        let document = web_sys::window().ok_or("no window")?.document().ok_or("no document")?;
        let a = document.create_element("a")?.dyn_into::<web_sys::HtmlAnchorElement>()?;
        a.set_href(&url);
        a.set_download(name);
        a.click();
        web_sys::Url::revoke_object_url(&url)?;
        Ok(())
    })();
    if let Err(e) = r {
        log::error!("download failed: {e:?}");
    }
}
