//! The guest compiled to machine code by wasmtime.

crate::wasm::runtime!(wasmtime, Wasmtime, wasmtime::Engine::new, instantiate);

fn trap(e: wasmtime::Error) -> Trap {
    use wasmtime::Trap::{MemoryOutOfBounds, OutOfFuel, UnreachableCodeReached};
    match e.downcast_ref::<wasmtime::Trap>() {
        Some(OutOfFuel) => Trap::Fuel,
        Some(UnreachableCodeReached | MemoryOutOfBounds) => Trap::Memory,
        _ => Trap::Other(format!("{e:#}")),
    }
}
