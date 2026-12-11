//! mac: the frame times of a report (present to present, `VICTORY_GPU=metal`)
//! in buckets, for the frame line's `frame_hist`. The line's `fps` is a 5 s
//! mean, and `worst_ms` one frame: a run's slow frames (its 1% low) are in
//! neither. A script adds the buckets of a run's lines and reads the frame
//! time 99% of its frames stay under.
//!
//! The text names each bucket by its upper edge in milliseconds, so the
//! edges may change without the script: `20:0,30:2,...,500:1,+:0` is no
//! frame under 20 ms, two from 20 to under 30, one from 300 to under 500,
//! none of 500 or more. Plain std; log only.

/// The buckets' upper edges, in milliseconds: fine where the M1 Max's
/// frames are (40 to 110 ms), coarse outside.
const EDGES_MS: [u64; 19] = [20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 125, 150, 200, 300, 500];

/// Frames by their time: bucket `i` holds those under `EDGES_MS[i]` and not
/// under the edge before; the last, those of the last edge or more.
#[derive(Clone, Copy, Default)]
pub(crate) struct Hist([u32; EDGES_MS.len() + 1]);

impl Hist {
    /// Counts a frame of `ns` nanoseconds.
    pub(crate) fn add(&mut self, ns: u64) {
        let bucket = EDGES_MS.partition_point(|&edge| ns >= edge * 1_000_000);
        self.0[bucket] = self.0[bucket].saturating_add(1);
    }

    /// The buckets as the frame line gives them.
    pub(crate) fn text(&self) -> String {
        let mut out = String::new();
        for (i, count) in self.0.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            match EDGES_MS.get(i) {
                Some(edge) => out.push_str(&format!("{edge}:{count}")),
                None => out.push_str(&format!("+:{count}")),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_counted_under_the_first_edge_over_its_time() {
        let mut h = Hist::default();
        for ms in [0u64, 19, 20, 29, 62, 64, 65, 499, 500, 9000] {
            h.add(ms * 1_000_000);
        }
        h.add(64_999_999);
        assert_eq!(
            h.text(),
            "20:2,30:2,40:0,45:0,50:0,55:0,60:0,65:3,70:1,75:0,80:0,90:0,100:0,110:0,125:0,150:0,200:0,300:0,500:1,+:2"
        );
        assert_eq!(h.0.iter().sum::<u32>(), 11);
        assert_eq!(Hist::default().text().matches(":0").count(), EDGES_MS.len() + 1);
        // The edges rise: a bucket is one span of times.
        assert!(EDGES_MS.windows(2).all(|w| w[0] < w[1]));
    }
}
