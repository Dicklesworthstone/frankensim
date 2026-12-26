//! Run a device from rows of numbers on stdin.
//!
//! ```text
//! perform DEVICE drive [linear]                rows of controls: a frame count
//!                                              and the eleven values of `Drive`
//! perform DEVICE orders [linear]               the same with the twelve values
//!                                              of `Orders`, for a body
//! perform DEVICE lag                           time a finger takes to the middle
//!                                              of each piston's travel, s
//! ... film DIR PLACES                          also write the take into DIR
//! ```
//!
//! Values move linearly to each row over its frames. A blank line brings a
//! fresh device. Without `film`, stdout receives the nine little-endian f32
//! probes of every frame. With it, DIR (which must be new) receives
//! `frames.f32` (those probes), `film.f32` (Pa at the places, every second
//! frame), `rows.f64` (48 and the controls, once a millisecond), and for a
//! body `body.f32` (its state every 4 ms), with `film.json` and `body.json`
//! to name the columns. PLACES lists a duct and a position in mm per line,
//! the ducts being `chain`, `tract` and the names of the loops.
use fs_valve_column_live::stream::{Stream, probes};
use fs_valve_column_live::{Body, Column, Description, Device, Frame, Orders};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::ops::Range;
use std::path::Path;

const EVERY: usize = 2;
const TRUNK: [[&str; 2]; 11] = [
    ["left lung", "mL"],
    ["right lung", "mL"],
    ["recoil", "Pa"],
    ["muscle", "Pa"],
    ["diaphragm", "mm"],
    ["out", "mL/s"],
    ["in", "mL/s"],
    ["jaw", "rad"],
    ["blade gap", "mm"],
    ["blade", "N"],
    ["corners", "mm2"],
];
const DIGIT: [[&str; 2]; 6] = [
    ["pad", "mm"],
    ["piston", "mm"],
    ["press", "N"],
    ["flexor", "N"],
    ["extensor", "N"],
    ["curl", "rad"],
];

struct Film {
    dir: std::path::PathBuf,
    wanted: Vec<(String, f64)>,
    nodes: Vec<usize>,
    frames: BufWriter<File>,
    field: BufWriter<File>,
    rows: BufWriter<File>,
    body: Option<BufWriter<File>>,
    state: Vec<f32>,
    count: usize,
}

impl Film {
    fn new(dir: &str, places: &str, with_body: bool) -> Self {
        let dir = Path::new(dir).to_path_buf();
        std::fs::create_dir(&dir).expect("the film's folder must be new");
        let open = |name: &str| {
            let file = File::create_new(dir.join(name)).expect("film file");
            BufWriter::with_capacity(1 << 20, file)
        };
        let wanted = std::fs::read_to_string(places)
            .expect("places")
            .lines()
            .filter_map(|l| {
                let (duct, x) = l.trim().rsplit_once(' ')?;
                Some((duct.to_owned(), x.parse().expect("a position in mm")))
            })
            .collect();
        Self {
            wanted,
            nodes: Vec::new(),
            frames: open("frames.f32"),
            field: open("film.f32"),
            rows: open("rows.f64"),
            body: with_body.then(|| open("body.f32")),
            state: Vec::new(),
            count: 0,
            dir,
        }
    }

    // Nearest node to each place, and the names of all columns.
    fn begin(&mut self, device: &Device, c: &Column) {
        let ends = |s: &[[f64; 2]]| [s[0][0] * 1e3, s[s.len() - 1][0] * 1e3];
        let mut ducts: Vec<(&str, Range<usize>, [f64; 2])> = Vec::new();
        for (line, nodes) in device.chain.iter().zip(c.chain_nodes()) {
            ducts.push(("chain", nodes.clone(), ends(&line.stations_m)));
        }
        for (d, nodes) in device.diverters.iter().zip(c.loop_nodes()) {
            ducts.push((&d.name, nodes.clone(), ends(&d.loop_line.stations_m)));
        }
        let tract = &device.supply.passage.stations_m;
        ducts.push(("tract", c.supply_nodes(), ends(tract)));
        let mut places = Vec::new();
        for (duct, x) in &self.wanted {
            let mut best = (f64::INFINITY, 0, 0.0);
            for (_, nodes, [a, b]) in ducts.iter().filter(|d| d.0 == duct) {
                for (i, node) in nodes.clone().enumerate() {
                    let at = a + (b - a) * i as f64 / (nodes.len() - 1).max(1) as f64;
                    if (at - x).abs() < best.0 {
                        best = ((at - x).abs(), node, at);
                    }
                }
            }
            assert!(best.0.is_finite(), "no duct named {duct}");
            self.nodes.push(best.1);
            places.push(format!("[\"{duct}\",{:.3}]", best.2));
        }
        let film = format!("{{\"every\":{EVERY},\"places\":[{}]}}", places.join(","));
        self.name("film.json", &film);
        if self.body.is_some() {
            let mut columns: Vec<String> = TRUNK
                .iter()
                .map(|[n, u]| format!("[\"{n}\",\"{u}\"]"))
                .collect();
            for d in &device.diverters {
                let k = d.name.trim_start_matches(|c: char| !c.is_ascii_digit());
                columns.extend(DIGIT.iter().map(|[n, u]| format!("[\"{n} {k}\",\"{u}\"]")));
            }
            let body = format!("{{\"step\":0.004,\"columns\":[{}]}}", columns.join(","));
            self.name("body.json", &body);
        }
    }

    fn name(&self, file: &str, text: &str) {
        let mut out = File::create_new(self.dir.join(file)).expect("film file");
        out.write_all(text.as_bytes()).unwrap();
    }

    fn frame(&mut self, device: &Device, f: &Frame, c: &Column, body: Option<&Body>) {
        if self.nodes.is_empty() {
            self.begin(device, c);
        }
        let put = |file: &mut BufWriter<File>, x: f32| file.write_all(&x.to_le_bytes()).unwrap();
        for x in probes(f) {
            put(&mut self.frames, x);
        }
        if self.count % EVERY == 0 {
            let p = c.network().pressures();
            for &n in &self.nodes {
                put(&mut self.field, p[n] as f32);
            }
        }
        self.count += 1;
        if self.count % 48 == 0 {
            for x in std::iter::once(48.0).chain(c.drive().values()) {
                self.rows.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        if let (Some(file), Some(body), 1) = (&mut self.body, body, self.count % 192) {
            self.state.clear();
            body.observe(&mut self.state);
            for &x in &self.state {
                put(file, x);
            }
        }
    }
}

fn lag(device: &Device) {
    let button = device.button.expect("the device has no buttons");
    let rest = Orders::from_values(&[0.0; Orders::LEN]);
    let body = Body::new(&button, &device.diverters, &rest).expect("body");
    for (i, d) in device.diverters.iter().enumerate() {
        let [down, up] = body.lag_s(i);
        println!("{} {down:.5} {up:.5}", d.name);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, kind, rest @ ..] = &args[..] else {
        panic!("perform DEVICE drive|orders|lag ...");
    };
    let text = std::fs::read_to_string(path).expect("device file");
    let device = Description::parse(&text).expect("device");
    let orders = match kind.as_str() {
        "lag" => return lag(&device),
        "drive" => false,
        "orders" => true,
        _ => panic!("rows are drive or orders"),
    };
    let mut film = rest
        .iter()
        .position(|a| a == "film")
        .map(|i| Film::new(&rest[i + 1], &rest[i + 2], orders));
    let mut stream = Stream::new(device.clone(), rest.iter().any(|a| a == "linear"));
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).expect("rows");
    let mut out = BufWriter::with_capacity(1 << 20, io::stdout().lock());
    for (n, line) in text.lines().enumerate() {
        let row: Vec<f64> = line
            .split_whitespace()
            .map(|w| w.parse().unwrap_or_else(|_| panic!("row {n}")))
            .collect();
        if row.is_empty() {
            stream.reset();
            continue;
        }
        let mut each = |f: &Frame, c: &Column, body: Option<&Body>| match &mut film {
            Some(film) => film.frame(&device, f, c, body),
            None => {
                for x in probes(f) {
                    out.write_all(&x.to_le_bytes()).unwrap();
                }
            }
        };
        let done = if orders {
            stream.order(&row, |f, c, b| each(f, c, Some(b)))
        } else {
            stream.row(&row, |f, c| each(f, c, None))
        };
        done.unwrap_or_else(|why| panic!("row {n}: {why}"));
    }
    out.flush().unwrap();
}
