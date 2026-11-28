//! The guest in the wasmi interpreter.

crate::wasm::runtime!(
    wasmi,
    Wasmi,
    |c| Ok(wasmi::Engine::new(c)),
    instantiate_and_start
);

fn trap(e: wasmi::Error) -> Trap {
    let text = e.to_string();
    match e.as_trap_code() {
        Some(wasmi::core::TrapCode::OutOfFuel) => Trap::Fuel,
        _ if text.contains("memory") || text.contains("unreachable") => Trap::Memory,
        _ => Trap::Other(text),
    }
}
