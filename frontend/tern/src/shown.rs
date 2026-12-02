//! The views of `Shown` results.

use serde_json::Value;
use tern_sdk::Node;
use tern_sdk::spans;
use tern_sdk::ui::{self, Column, TableRow, TextAlign, TextCell, Token, Tone, Truncate};
use tessera_tasks::task::Shown;

/// The node for one `Shown` result.
pub(crate) fn view<M>(shown: &Shown<'_>) -> Node<M> {
    match shown {
        Shown::Size(v) => size_view(v).into(),
        Shown::Kernels(v) => kernels_view(v).into(),
        Shown::Markdown(text) => ui::md(text.to_string()).into(),
        Shown::Hosts(rows) => hosts_view(rows),
        Shown::Failed(message, hint) => failed_view(message, hint.as_deref()).into(),
    }
}

fn gbytes(n: u64) -> String {
    format!("{:.1} GB", n as f64 / 1e9)
}

fn gbytes_signed(n: i64) -> String {
    format!("{:.1} GB", n as f64 / 1e9)
}

fn num(v: Option<&Value>) -> Option<u64> {
    v.and_then(|v| v.as_u64())
}

fn size_view<M>(v: &Value) -> ui::Col<M> {
    let boot = v.get("boot");
    let mut col = match boot {
        Some(boot) => boot_view(boot),
        None => plan_view(v),
    };
    let mut items = Vec::new();
    if let Some(model) = v.get("model").and_then(|m| m.as_str()) {
        items.push(("Model", model.to_owned()));
    }
    if let Some(ctx) = v.get("ctx").and_then(|c| c.as_u64()) {
        items.push(("ctx", ctx.to_string()));
    }
    if let Some(slots) = v.get("slots").and_then(|s| s.as_u64()) {
        items.push(("Slots", slots.to_string()));
    }
    if let Some(device) = v.get("device") {
        let name = device.get("name").and_then(|n| n.as_str()).unwrap_or("");
        let backend = device.get("backend").and_then(|b| b.as_str()).unwrap_or("");
        if !name.is_empty() || !backend.is_empty() {
            items.push(("Device", format!("{name} — {backend}")));
        }
    }
    if boot.is_none() {
        for (key, value) in [
            ("Weights", num(v.get("weights"))),
            ("kv", num(v.get("kv"))),
            ("Scratch", num(v.get("scratch"))),
            ("Load copy", num(v.get("load_copy"))),
            ("Attic", num(v.get("attic"))),
        ] {
            if let Some(value) = value {
                items.push((key, gbytes(value)));
            }
        }
    }
    if let Some(host) = v.get("host") {
        if let Some(total) = num(host.get("total")) {
            items.push(("Host total", gbytes(total)));
        }
        if let Some(available) = num(host.get("available")) {
            items.push(("Host available", gbytes(available)));
        }
    }
    let mut kv = ui::kv();
    for (key, value) in items {
        kv = kv.item(key, value);
    }
    col = col.child(kv);
    col
}

fn plan_view<M>(v: &Value) -> ui::Col<M> {
    let mut items = Vec::new();
    if let Some(need) = num(v.get("need")) {
        items.push(ui::StatItem::new("Need", gbytes(need)));
    }
    if let Some(free) = v
        .get("device")
        .and_then(|d| d.get("free"))
        .and_then(Value::as_u64)
    {
        items.push(ui::StatItem::new("Device free", gbytes(free)));
    }
    if let Some(headroom) = v.get("headroom").and_then(Value::as_i64) {
        let tone = if headroom < 0 {
            Tone::Error
        } else {
            Tone::Success
        };
        items.push(ui::StatItem::new("Headroom", gbytes_signed(headroom)).tone(tone));
    }
    if let Some(fits) = v.get("fits").and_then(Value::as_bool) {
        let tone = if fits { Tone::Success } else { Tone::Error };
        let value = if fits { "yes" } else { "no" };
        items.push(ui::StatItem::new("Fits", value).tone(tone));
    }
    ui::col().child(ui::stats(items))
}

fn boot_view<M>(boot: &Value) -> ui::Col<M> {
    let mut items = Vec::new();
    if let Some(seconds) = boot.get("load_seconds").and_then(Value::as_f64) {
        items.push(ui::StatItem::new("Load", format!("{seconds:.1} s")));
    }
    if let Some(seconds) = boot.get("first_step_seconds").and_then(Value::as_f64) {
        items.push(ui::StatItem::new("First step", format!("{seconds:.1} s")));
    }
    if let Some(rss) = num(boot.get("peak_rss")) {
        items.push(ui::StatItem::new("Peak memory", gbytes(rss)));
    }
    if let Some(used) = num(boot.get("peak_device_used")) {
        items.push(ui::StatItem::new("Peak device", gbytes(used)));
    }
    let mut col = ui::col().child(ui::stats(items));
    if let Some(phases) = boot.get("phases").and_then(Value::as_array) {
        col = col.child(phases_table(phases));
    }
    col
}

fn phases_table<M>(phases: &[Value]) -> Node<M> {
    let mut table = ui::table();
    table = table.col(Column::new("name", "Name").grow(1.0));
    table = table.col(
        Column::new("seconds", "Seconds")
            .align(TextAlign::End)
            .mono(true),
    );
    for (i, phase) in phases.iter().enumerate() {
        let name = phase.get("name").and_then(|n| n.as_str()).unwrap_or("");
        let seconds = phase.get("seconds").and_then(Value::as_f64).unwrap_or(0.0);
        let row = TableRow::new(format!("phase{i}"))
            .cell("name", TextCell::new(name))
            .cell("seconds", TextCell::new(format!("{seconds:.1}")));
        table = table.row(row);
    }
    table.into()
}

fn kernels_view<M>(v: &Value) -> ui::Col<M> {
    let mut items = Vec::new();
    if let Some(total) = num(v.get("total")) {
        items.push(ui::StatItem::new("Kernels", total.to_string()));
    }
    if let Some(failed) = num(v.get("failed")) {
        items.push(ui::StatItem::new("Failed", failed.to_string()).tone(Tone::Error));
    }
    if let Some(spilling) = num(v.get("spilling")) {
        items.push(ui::StatItem::new("Spilling", spilling.to_string()).tone(Tone::Warning));
    }
    let mut col = ui::col().child(ui::stats(items));
    let arch = v.get("arch").and_then(|a| a.as_str()).unwrap_or("");
    let nvrtc = v.get("nvrtc").and_then(|n| n.as_str()).unwrap_or("none");
    let ptxas = v.get("ptxas").and_then(|p| p.as_str()).unwrap_or("off");
    let note = spans![
        ui::span("arch "),
        ui::span(arch.to_owned()).style(Token::Mono),
        ui::span(" · nvrtc "),
        ui::span(nvrtc.to_owned()).style(Token::Mono),
        ui::span(" · ptxas "),
        ui::span(ptxas.to_owned()).style(Token::Mono),
    ];
    col = col.child(ui::text(note).tone(Tone::Muted));
    if let Some(kernels) = v.get("kernels").and_then(Value::as_array) {
        col = col.child(kernels_table(kernels));
        for kernel in kernels {
            if let Some(error) = kernel.get("error").and_then(|e| e.as_str()) {
                let entry = kernel
                    .get("entry")
                    .and_then(|e| e.as_str())
                    .unwrap_or("kernel");
                let err_card = ui::card()
                    .head(entry.to_owned())
                    .child(ui::code(error.to_owned()))
                    .tone(Tone::Error);
                col = col.child(err_card);
            }
        }
    }
    col
}

fn kernels_table<M>(kernels: &[Value]) -> Node<M> {
    let mut table = ui::table();
    table = table.col(Column::new("kernel", "Kernel").grow(1.0));
    table = table.col(Column::new("rule", "Rule"));
    table = table.col(Column::new("kind", "Kind"));
    table = table.col(Column::new("regs", "Regs").align(TextAlign::End).mono(true));
    table = table.col(
        Column::new("smem", "Shared")
            .align(TextAlign::End)
            .mono(true),
    );
    table = table.col(
        Column::new("spill", "Spill")
            .align(TextAlign::End)
            .mono(true),
    );
    for (i, kernel) in kernels.iter().enumerate() {
        let entry = kernel.get("entry").and_then(|e| e.as_str()).unwrap_or("");
        let rule = kernel.get("rule").and_then(|r| r.as_str()).unwrap_or("");
        let kind = kernel.get("kind").and_then(|k| k.as_str()).unwrap_or("");
        let failed = kernel.get("error").and_then(|e| e.as_str()).is_some();
        let dot = if failed { Tone::Error } else { Tone::Success };
        let stats = kernel.get("stats");
        let regs = stats.and_then(|s| s.get("regs")).and_then(Value::as_u64);
        let smem = stats.and_then(|s| s.get("smem")).and_then(Value::as_u64);
        let spill = stats
            .and_then(|s| s.get("spill_bytes"))
            .and_then(Value::as_u64);
        let row = TableRow::new(format!("kernel{i}"))
            .cell("kernel", TextCell::new(entry).dot(dot))
            .cell("rule", TextCell::new(rule))
            .cell("kind", TextCell::new(kind))
            .cell(
                "regs",
                TextCell::new(regs.map(|n| n.to_string()).unwrap_or("?".into())),
            )
            .cell(
                "smem",
                TextCell::new(smem.map(|n| n.to_string()).unwrap_or("?".into())),
            )
            .cell(
                "spill",
                TextCell::new(spill.map(|n| n.to_string()).unwrap_or("?".into())),
            );
        table = table.row(row);
    }
    table.into()
}

fn hosts_view<M>(rows: &[Value]) -> Node<M> {
    let mut table = ui::table();
    table = table.col(Column::new("host", "Host").grow(1.0));
    table = table.col(Column::new("platform", "Platform"));
    table = table.col(Column::new("state", "State"));
    table = table.col(Column::new("path", "Path").truncate(Truncate::Middle));
    table = table.col(Column::new("version", "Version").mono(true));
    for (i, row) in rows.iter().enumerate() {
        let host = row.get("host").and_then(|h| h.as_str()).unwrap_or("");
        let failed = row.get("error").and_then(|e| e.as_str()).is_some();
        let dot = if failed { Tone::Error } else { Tone::Success };
        let mut table_row =
            TableRow::new(format!("host{i}")).cell("host", TextCell::new(host).dot(dot));
        if let Some(platform) = row.get("platform").and_then(|p| p.as_str()) {
            table_row = table_row.cell("platform", TextCell::new(platform));
        }
        let state: tern_sdk::ui::Text = match row.get("error").and_then(|e| e.as_str()) {
            Some(error) => spans![ui::span(error.to_owned()).style(Token::Error)].into(),
            None => row
                .get("state")
                .and_then(|s| s.as_str())
                .map(|s| spans![ui::span(s.to_owned())].into())
                .unwrap_or_default(),
        };
        table_row = table_row.cell("state", TextCell::new(state));
        if let Some(path) = row.get("path").and_then(|p| p.as_str()) {
            table_row = table_row.cell("path", TextCell::new(path));
        }
        if let Some(version) = row.get("version").and_then(|v| v.as_str()) {
            table_row = table_row.cell("version", TextCell::new(version));
        }
        table = table.row(table_row);
    }
    table.into()
}

fn failed_view<M>(message: &str, hint: Option<&str>) -> ui::Col<M> {
    let mut col = ui::col().child(
        ui::card()
            .tone(Tone::Error)
            .head("tesserax failed")
            .child(ui::code(message.to_owned())),
    );
    if let Some(hint) = hint {
        col = col.child(
            ui::text(spans![ui::span(hint.to_owned()).style(Token::Muted)]).tone(Tone::Muted),
        );
    }
    col
}
