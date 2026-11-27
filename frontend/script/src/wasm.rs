//! QuickJS compiled to wasm, run in wasmi with fuel limits.

use crate::{Array, Engine, Error, Limits};
use serde_json::Value;
use wasmi::{
    Caller, Config, Instance, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder,
    TypedFunc,
};

/// The compiled guest module. Cheap to clone and `Send`.
#[derive(Clone)]
pub struct Guest {
    engine: wasmi::Engine,
    module: Module,
}

impl Guest {
    /// Compiles the guest's wasm bytes.
    pub fn new(bytes: &[u8]) -> Result<Self, Error> {
        let mut config = Config::default();
        config.consume_fuel(true);
        let engine = wasmi::Engine::new(&config);
        let module = Module::new(&engine, bytes).map_err(|e| guest("guest", e))?;
        Ok(Self { engine, module })
    }
}

/// A failure inside the guest machinery, not in the script.
fn guest(name: &str, e: impl std::fmt::Display) -> Error {
    Error::Thrown(name.into(), format!("wasm guest: {e}"))
}

struct Data {
    limits: StoreLimits,
    name: String,
}

/// One instance, its memory and the exports a call uses.
struct Live {
    store: Store<Data>,
    memory: Memory,
    alloc: TypedFunc<u32, u32>,
    free: TypedFunc<(u32, u32), ()>,
    instance: Instance,
}

/// A script in its own guest instance.
pub(crate) struct Wasm {
    guest: Guest,
    name: String,
    source: String,
    limits: Limits,
    /// `None` after a trap, so the next call starts fresh.
    live: Option<Live>,
}

impl Wasm {
    pub fn load(guest: &Guest, name: &str, source: &str, limits: Limits) -> Result<Self, Error> {
        let mut wasm = Self {
            guest: guest.clone(),
            name: name.into(),
            source: source.into(),
            limits,
            live: None,
        };
        wasm.reset()?;
        Ok(wasm)
    }

    /// A new instance with the module loaded.
    fn start(&self) -> Result<Live, Error> {
        let name = &self.name;
        let limits = StoreLimitsBuilder::new()
            .memory_size(self.limits.memory)
            .build();
        let data = Data {
            limits,
            name: name.clone(),
        };
        let mut store = Store::new(&self.guest.engine, data);
        store.limiter(|d| &mut d.limits);
        let mut linker = Linker::<Data>::new(&self.guest.engine);
        let log = |caller: Caller<Data>, at: u32, len: u32| {
            let memory = caller.get_export("memory").and_then(|e| e.into_memory());
            let Some(memory) = memory else { return };
            let bytes = memory.data(&caller).get(at as usize..(at + len) as usize);
            let line = String::from_utf8_lossy(bytes.unwrap_or_default());
            eprintln!("{}: {line}", caller.data().name);
        };
        linker
            .func_wrap("env", "tessera_log", log)
            .map_err(|e| guest(name, e))?;
        // A fixed clock keeps runs repeatable.
        let clock = || -> f64 { 0.0 };
        let clock = linker.func_wrap("env", "__rquickjs_host_now_us", clock);
        clock.map_err(|e| guest(name, e))?;
        store
            .set_fuel(self.limits.fuel)
            .map_err(|e| guest(name, e))?;
        let instance = linker.instantiate_and_start(&mut store, &self.guest.module);
        let instance = instance.map_err(|e| self.trapped(e))?;
        let memory = instance.get_memory(&store, "memory");
        let memory = memory.ok_or_else(|| guest(name, "no memory export"))?;
        let alloc = instance.get_typed_func(&store, "buf_alloc");
        let free = instance.get_typed_func(&store, "buf_free");
        let mut live = Live {
            store,
            memory,
            alloc: alloc.map_err(|e| guest(name, e))?,
            free: free.map_err(|e| guest(name, e))?,
            instance,
        };
        let (source, budget) = (self.source.clone(), self.limits.memory as u32 / 4 * 3);
        let status = self.run(&mut live, |live, put| {
            let (n, s) = (put(live, name.as_bytes())?, put(live, source.as_bytes())?);
            let f = live
                .instance
                .get_typed_func::<(u32, u32, u32, u32, u32), u32>(&live.store, "load");
            let f = f.map_err(|e| guest(name, e))?;
            f.call(&mut live.store, (n.0, n.1, s.0, s.1, budget))
                .map_err(|e| self.trapped(e))
        })?;
        self.status(&mut live, status)?;
        Ok(live)
    }

    /// Runs `f` with `put`, then frees what `put` copied in.
    fn run<T>(
        &self,
        live: &mut Live,
        f: impl FnOnce(
            &mut Live,
            &mut dyn FnMut(&mut Live, &[u8]) -> Result<(u32, u32), Error>,
        ) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut held = Vec::new();
        let mut put = |live: &mut Live, bytes: &[u8]| -> Result<(u32, u32), Error> {
            let len = bytes.len() as u32;
            let at = live
                .alloc
                .call(&mut live.store, len)
                .map_err(|e| self.trapped(e))?;
            let memory = live.memory;
            memory
                .write(&mut live.store, at as usize, bytes)
                .map_err(|e| guest(&self.name, e))?;
            held.push((at, len));
            Ok((at, len))
        };
        let out = f(live, &mut put);
        for (at, len) in held {
            let _ = live.free.call(&mut live.store, (at, len));
        }
        out
    }

    /// The guest's output text after a call.
    fn output(&self, live: &mut Live) -> Result<String, Error> {
        let get = |live: &mut Live, name: &str| -> Result<u32, Error> {
            let f = live.instance.get_typed_func::<(), u32>(&live.store, name);
            let f = f.map_err(|e| guest(&self.name, e))?;
            f.call(&mut live.store, ()).map_err(|e| self.trapped(e))
        };
        let (at, len) = (get(live, "out_ptr")?, get(live, "out_len")?);
        let bytes = live
            .memory
            .data(&live.store)
            .get(at as usize..(at + len) as usize);
        let bytes = bytes.ok_or_else(|| guest(&self.name, "output out of bounds"))?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// The result for a guest status and its output text.
    fn status(&self, live: &mut Live, status: u32) -> Result<String, Error> {
        let out = self.output(live)?;
        let name = self.name.clone();
        match status {
            0 => Ok(out),
            2 => Err(Error::Memory(name, self.limits.memory)),
            3 => Err(Error::Missing(name, out)),
            _ => Err(Error::Thrown(name, out)),
        }
    }

    /// The error for a trap. The instance is then unusable.
    fn trapped(&self, e: wasmi::Error) -> Error {
        let name = self.name.clone();
        let text = e.to_string();
        match e.as_trap_code() {
            Some(wasmi::core::TrapCode::OutOfFuel) => Error::Fuel(name, self.limits.fuel),
            _ if text.contains("memory") || text.contains("unreachable") => {
                Error::Memory(name, self.limits.memory)
            }
            _ => guest(&name, text),
        }
    }

    fn call_live(
        &self,
        live: &mut Live,
        function: &str,
        context: &str,
        arrays: &mut [Array],
    ) -> Result<Value, Error> {
        live.store
            .set_fuel(self.limits.fuel)
            .map_err(|e| guest(&self.name, e))?;
        let status = self.run(live, |live, put| {
            let f = put(live, function.as_bytes())?;
            let c = put(live, context.as_bytes())?;
            let mut desc = Vec::new();
            for (name, data) in arrays.iter() {
                let n = put(live, name.as_bytes())?;
                // The guest takes ownership of this buffer.
                let len = data.len() as u32 * 4;
                let at = live
                    .alloc
                    .call(&mut live.store, len)
                    .map_err(|e| self.trapped(e))?;
                let memory = live.memory.data_mut(&mut live.store);
                let to = memory.get_mut(at as usize..(at + len) as usize);
                let to = to.ok_or_else(|| guest(&self.name, "array out of bounds"))?;
                for (to, v) in to.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
                    *to = v.to_ne_bytes();
                }
                desc.extend([n.0, n.1, at, data.len() as u32]);
            }
            let bytes: Vec<u8> = desc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let d = put(live, &bytes)?;
            let call = live
                .instance
                .get_typed_func::<(u32, u32, u32, u32, u32, u32), u32>(&live.store, "call");
            let call = call.map_err(|e| guest(&self.name, e))?;
            let args = (f.0, f.1, c.0, c.1, d.0, arrays.len() as u32);
            let status = call
                .call(&mut live.store, args)
                .map_err(|e| self.trapped(e))?;
            if status == 0 {
                let memory = live.memory.data(&live.store);
                for (i, (_, data)) in arrays.iter_mut().enumerate() {
                    let field = d.0 as usize + i * 16 + 8;
                    let at = memory.get(field..field + 4).and_then(|b| b.try_into().ok());
                    let at =
                        u32::from_le_bytes(at.ok_or_else(|| guest(&self.name, "bad descriptor"))?)
                            as usize;
                    let from = memory.get(at..at + data.len() * 4);
                    let from = from.ok_or_else(|| guest(&self.name, "array out of bounds"))?;
                    for (to, b) in data.iter_mut().zip(from.as_chunks::<4>().0) {
                        *to = f32::from_ne_bytes(*b);
                    }
                }
            }
            Ok(status)
        })?;
        let out = self.status(live, status)?;
        serde_json::from_str(&out).map_err(|_| Error::Return(self.name.clone(), function.into()))
    }
}

impl Engine for Wasm {
    fn fuel_left(&self) -> Option<u64> {
        self.live.as_ref().and_then(|l| l.store.get_fuel().ok())
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.live = None;
        self.live = Some(self.start()?);
        Ok(())
    }

    fn has(&mut self, function: &str) -> bool {
        let Some(mut live) = self.live.take() else {
            return false;
        };
        let found = self.run(&mut live, |live, put| {
            let n = put(live, function.as_bytes())?;
            let f = live
                .instance
                .get_typed_func::<(u32, u32), u32>(&live.store, "has");
            let f = f.map_err(|e| guest(&self.name, e))?;
            f.call(&mut live.store, n).map_err(|e| self.trapped(e))
        });
        self.live = Some(live);
        found.is_ok_and(|f| f == 1)
    }

    fn call(
        &mut self,
        function: &str,
        context: &str,
        arrays: &mut [Array],
    ) -> Result<Value, Error> {
        let mut live = match self.live.take() {
            Some(live) => live,
            None => self.start()?,
        };
        let out = self.call_live(&mut live, function, context, arrays);
        // A trapped guest is in an unknown state.
        let trapped = matches!(&out, Err(Error::Fuel(..)) | Err(Error::Memory(..)));
        if !trapped {
            self.live = Some(live);
        }
        out
    }
}
