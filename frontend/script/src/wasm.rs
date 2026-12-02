//! QuickJS compiled to wasm, run with fuel and memory limits.

use crate::{Array, Engine, Error, Limits};
use flate2::read::GzDecoder;
use serde_json::Value;
use std::cell::RefCell;
use std::io::Read;
use std::rc::Rc;
use std::sync::Arc;

/// Unpacks the gzip-compressed QuickJS wasm guest.
pub(crate) fn bundled_wasm() -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::with_capacity(tessera_quickjs_wasm::WASM_LEN);
    GzDecoder::new(tessera_quickjs_wasm::WASM_GZ)
        .read_to_end(&mut bytes)
        .map_err(|e| guest("guest", e))?;
    Ok(bytes)
}

/// Host functions a script calls as `host(name, args)`.
pub type Host = Rc<RefCell<dyn FnMut(&str, Value) -> Result<Value, String>>>;

/// Why a guest call stopped early.
pub(crate) enum Trap {
    Fuel,
    Memory,
    Other(String),
}

/// One guest instance in a wasm runtime.
pub(crate) trait Vm {
    /// Calls an export. A void export returns 0 here.
    fn call(&mut self, name: &str, args: &[u32]) -> Result<u32, Trap>;
    fn memory(&mut self) -> &mut [u8];
    fn set_fuel(&mut self, fuel: u64) -> Result<(), String>;
    fn fuel(&self) -> Option<u64>;
}

/// A compiled guest module in one wasm runtime.
pub(crate) trait Runtime: Send + Sync {
    /// A new instance with host imports and fuel.
    fn start(&self, name: &str, limits: &Limits, host: Option<Host>) -> Result<Box<dyn Vm>, Trap>;
}

/// The compiled guest module. Cheap to clone and `Send`.
#[derive(Clone)]
pub struct Guest(Arc<dyn Runtime>);

impl Guest {
    /// Compiles the guest for the wasmi interpreter.
    pub fn new(bytes: &[u8]) -> Result<Self, Error> {
        let runtime = crate::wasmi::Wasmi::new(bytes).map_err(|e| guest("guest", e))?;
        Ok(Self(Arc::new(runtime)))
    }

    /// The bundled QuickJS guest for wasmi.
    pub fn bundled() -> Result<Self, Error> {
        Self::new(&bundled_wasm()?)
    }

    /// Compiles the guest to machine code with wasmtime.
    pub fn compiled(bytes: &[u8]) -> Result<Self, Error> {
        #[cfg(feature = "wasmtime")]
        {
            let runtime = crate::wasmtime::Wasmtime::new(bytes);
            Ok(Self(Arc::new(runtime.map_err(|e| guest("guest", e))?)))
        }
        #[cfg(not(feature = "wasmtime"))]
        {
            let _ = bytes;
            Err(Error::Unsupported)
        }
    }
}

/// A failure inside the guest machinery, not in the script.
fn guest(name: &str, e: impl std::fmt::Display) -> Error {
    Error::Thrown(name.into(), format!("wasm guest: {e}"))
}

/// Guest text at `at`, empty when out of bounds.
pub(crate) fn text(memory: &[u8], at: u32, len: u32) -> String {
    let bytes = memory.get(at as usize..(at as usize).saturating_add(len as usize));
    String::from_utf8_lossy(bytes.unwrap_or_default()).into_owned()
}

/// The reply JSON for one host call from the guest.
pub(crate) fn reply(host: Option<&Host>, name: &str, args: &str) -> Vec<u8> {
    let args = serde_json::from_str(args).unwrap_or(Value::Null);
    let out = match host {
        Some(host) => (host.borrow_mut())(name, args),
        None => Err(format!("no host function {name}")),
    };
    let out = match out {
        Ok(ok) => serde_json::json!({ "ok": ok }),
        Err(error) => serde_json::json!({ "error": error }),
    };
    out.to_string().into_bytes()
}

/// Makes `Runtime` and `Vm` for one wasm crate.
macro_rules! runtime {
    ($rt:ident, $name:ident, $engine:expr, $instantiate:ident) => {
        use $crate::wasm::{Host, Trap, Vm, reply, text};

        pub(crate) struct $name {
            engine: $rt::Engine,
            module: $rt::Module,
        }

        impl $name {
            pub fn new(bytes: &[u8]) -> Result<Self, $rt::Error> {
                let mut config = $rt::Config::default();
                config.consume_fuel(true);
                let make: fn(&$rt::Config) -> Result<$rt::Engine, $rt::Error> = $engine;
                let engine = make(&config)?;
                let module = $rt::Module::new(&engine, bytes)?;
                Ok(Self { engine, module })
            }
        }

        struct Data {
            limits: $rt::StoreLimits,
            name: String,
            host: Option<Host>,
            /// The last host call's reply, until the guest copies it.
            reply: Vec<u8>,
        }

        struct Live {
            store: $rt::Store<Data>,
            memory: $rt::Memory,
            instance: $rt::Instance,
        }

        impl $crate::wasm::Runtime for $name {
            fn start(
                &self,
                name: &str,
                limits: &$crate::Limits,
                host: Option<Host>,
            ) -> Result<Box<dyn Vm>, Trap> {
                let other = |e: &dyn std::fmt::Display| Trap::Other(e.to_string());
                let memory = $rt::StoreLimitsBuilder::new().memory_size(limits.memory);
                let data = Data {
                    limits: memory.build(),
                    name: name.into(),
                    host,
                    reply: Vec::new(),
                };
                let mut store = $rt::Store::new(&self.engine, data);
                store.limiter(|d| &mut d.limits);
                store.set_fuel(limits.fuel).map_err(|e| other(&e))?;
                let mut linker = $rt::Linker::<Data>::new(&self.engine);
                let log = |mut caller: $rt::Caller<Data>, at: u32, len: u32| {
                    let memory = caller.get_export("memory").and_then(|e| e.into_memory());
                    if let Some(memory) = memory {
                        let (bytes, data) = memory.data_and_store_mut(&mut caller);
                        eprintln!("{}: {}", data.name, text(bytes, at, len));
                    }
                };
                let linked = linker.func_wrap("env", "tessera_log", log);
                linked.map_err(|e| other(&e))?;
                let call = |mut caller: $rt::Caller<Data>, np: u32, nl: u32, ap: u32, al: u32| {
                    let memory = caller.get_export("memory").and_then(|e| e.into_memory());
                    let Some(memory) = memory else { return 0 };
                    let (bytes, data) = memory.data_and_store_mut(&mut caller);
                    let (name, args) = (text(bytes, np, nl), text(bytes, ap, al));
                    data.reply = reply(data.host.as_ref(), &name, &args);
                    data.reply.len() as u32
                };
                let linked = linker.func_wrap("env", "tessera_host", call);
                linked.map_err(|e| other(&e))?;
                let copy = |mut caller: $rt::Caller<Data>, at: u32| {
                    let memory = caller.get_export("memory").and_then(|e| e.into_memory());
                    let Some(memory) = memory else { return };
                    let (bytes, data) = memory.data_and_store_mut(&mut caller);
                    let to = bytes.get_mut(at as usize..at as usize + data.reply.len());
                    if let Some(to) = to {
                        to.copy_from_slice(&data.reply);
                    }
                };
                let linked = linker.func_wrap("env", "tessera_reply", copy);
                linked.map_err(|e| other(&e))?;
                // A fixed clock keeps runs repeatable.
                let clock = || -> f64 { 0.0 };
                let linked = linker.func_wrap("env", "__rquickjs_host_now_us", clock);
                linked.map_err(|e| other(&e))?;
                let instance = linker
                    .$instantiate(&mut store, &self.module)
                    .map_err(trap)?;
                let memory = instance.get_memory(&mut store, "memory");
                let memory = memory.ok_or_else(|| Trap::Other("no memory export".into()))?;
                Ok(Box::new(Live {
                    store,
                    memory,
                    instance,
                }))
            }
        }

        impl Vm for Live {
            fn call(&mut self, name: &str, args: &[u32]) -> Result<u32, Trap> {
                let f = self.instance.get_func(&mut self.store, name);
                let f = f.ok_or_else(|| Trap::Other(format!("no export {name}")))?;
                let args: Vec<$rt::Val> = args.iter().map(|&a| $rt::Val::I32(a as i32)).collect();
                let mut out = [$rt::Val::I32(0)];
                let n = f.ty(&self.store).results().len().min(1);
                f.call(&mut self.store, &args, &mut out[..n])
                    .map_err(trap)?;
                Ok(out[0].i32().unwrap_or_default() as u32)
            }

            fn memory(&mut self) -> &mut [u8] {
                self.memory.data_mut(&mut self.store)
            }

            fn set_fuel(&mut self, fuel: u64) -> Result<(), String> {
                self.store.set_fuel(fuel).map_err(|e| e.to_string())
            }

            fn fuel(&self) -> Option<u64> {
                self.store.get_fuel().ok()
            }
        }
    };
}
pub(crate) use runtime;

/// A script in its own guest instance.
pub(crate) struct Wasm {
    guest: Guest,
    name: String,
    source: String,
    limits: Limits,
    host: Option<Host>,
    /// `None` after a trap, so the next call starts fresh.
    live: Option<Box<dyn Vm>>,
}

impl Wasm {
    pub fn load(
        guest: &Guest,
        name: &str,
        source: &str,
        limits: Limits,
        host: Option<Host>,
    ) -> Result<Self, Error> {
        let mut wasm = Self {
            guest: guest.clone(),
            name: name.into(),
            source: source.into(),
            limits,
            host,
            live: None,
        };
        wasm.reset()?;
        Ok(wasm)
    }

    /// A new instance with the module loaded.
    fn start(&self) -> Result<Box<dyn Vm>, Error> {
        let mut live = self
            .guest
            .0
            .start(&self.name, &self.limits, self.host.clone())
            .map_err(|t| self.trapped(t))?;
        let budget = self.limits.memory as u32 / 4 * 3;
        let status = self.run(live.as_mut(), |live, put| {
            let n = put(live, self.name.as_bytes())?;
            let s = put(live, self.source.as_bytes())?;
            self.call_vm(live, "load", &[n.0, n.1, s.0, s.1, budget])
        })?;
        self.status(live.as_mut(), status)?;
        Ok(live)
    }

    fn call_vm(&self, live: &mut dyn Vm, name: &str, args: &[u32]) -> Result<u32, Error> {
        live.call(name, args).map_err(|t| self.trapped(t))
    }

    /// Runs `f` with `put`, then frees what `put` copied in.
    fn run<T>(
        &self,
        live: &mut dyn Vm,
        f: impl FnOnce(
            &mut dyn Vm,
            &mut dyn FnMut(&mut dyn Vm, &[u8]) -> Result<(u32, u32), Error>,
        ) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut held = Vec::new();
        let mut put = |live: &mut dyn Vm, bytes: &[u8]| -> Result<(u32, u32), Error> {
            let (at, len) = self.alloc(live, bytes.len())?;
            live.memory()[at as usize..][..bytes.len()].copy_from_slice(bytes);
            held.push((at, len));
            Ok((at, len))
        };
        let out = f(live, &mut put);
        for (at, len) in held {
            let _ = live.call("buf_free", &[at, len]);
        }
        out
    }

    /// Guest memory for `len` bytes, checked against the memory bounds.
    fn alloc(&self, live: &mut dyn Vm, len: usize) -> Result<(u32, u32), Error> {
        let at = self.call_vm(live, "buf_alloc", &[len as u32])?;
        if live.memory().len() < at as usize + len {
            return Err(guest(&self.name, "allocation out of bounds"));
        }
        Ok((at, len as u32))
    }

    /// The guest's output text after a call.
    fn output(&self, live: &mut dyn Vm) -> Result<String, Error> {
        let at = self.call_vm(live, "out_ptr", &[])? as usize;
        let len = self.call_vm(live, "out_len", &[])? as usize;
        let bytes = live.memory().get(at..at + len);
        let bytes = bytes.ok_or_else(|| guest(&self.name, "output out of bounds"))?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// The result for a guest status and its output text.
    fn status(&self, live: &mut dyn Vm, status: u32) -> Result<String, Error> {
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
    fn trapped(&self, trap: Trap) -> Error {
        let name = self.name.clone();
        match trap {
            Trap::Fuel => Error::Fuel(name, self.limits.fuel),
            Trap::Memory => Error::Memory(name, self.limits.memory),
            Trap::Other(text) => guest(&name, text),
        }
    }

    fn call_live(
        &self,
        live: &mut dyn Vm,
        function: &str,
        context: &str,
        arrays: &mut [Array],
    ) -> Result<Value, Error> {
        live.set_fuel(self.limits.fuel)
            .map_err(|e| guest(&self.name, e))?;
        let status = self.run(live, |live, put| {
            let f = put(live, function.as_bytes())?;
            let c = put(live, context.as_bytes())?;
            let mut desc = Vec::new();
            for (name, data) in arrays.iter() {
                let n = put(live, name.as_bytes())?;
                // The guest takes ownership of this buffer.
                let (at, len) = self.alloc(live, data.len() * 4)?;
                let to = &mut live.memory()[at as usize..][..len as usize];
                for (to, v) in to.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
                    *to = v.to_ne_bytes();
                }
                desc.extend([n.0, n.1, at, data.len() as u32]);
            }
            let bytes: Vec<u8> = desc.iter().flat_map(|v| v.to_le_bytes()).collect();
            let d = put(live, &bytes)?;
            let args = [f.0, f.1, c.0, c.1, d.0, arrays.len() as u32];
            let status = self.call_vm(live, "call", &args)?;
            if status == 0 {
                let memory = live.memory();
                for (i, (_, data)) in arrays.iter_mut().enumerate() {
                    let field = d.0 as usize + i * 16 + 8;
                    let at = memory.get(field..field + 4).and_then(|b| b.try_into().ok());
                    let at = at.ok_or_else(|| guest(&self.name, "bad descriptor"))?;
                    let at = u32::from_le_bytes(at) as usize;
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
        self.live.as_ref().and_then(|l| l.fuel())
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
        let found = self.run(live.as_mut(), |live, put| {
            let n = put(live, function.as_bytes())?;
            self.call_vm(live, "has", &[n.0, n.1])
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
        let out = self.call_live(live.as_mut(), function, context, arrays);
        // A trapped guest is in an unknown state.
        let trapped = matches!(&out, Err(Error::Fuel(..)) | Err(Error::Memory(..)));
        if !trapped {
            self.live = Some(live);
        }
        out
    }
}
