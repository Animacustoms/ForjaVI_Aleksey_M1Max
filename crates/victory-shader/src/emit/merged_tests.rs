//! `Options::merged_draws`: the search a merged mesh program makes for its
//! draw (`Lower::merged_draw`), mirrored here step for step, and the
//! translation of a merged pair's parts.

/// The draw a merged mesh program's thread group `group` belongs to, as its
/// translation finds it: from `starts` (each draw's first group, then the
/// grid's end), the last draw whose first group is at or before `group`.
fn search(starts: &[u32], group: u32) -> u32 {
    let draws = (starts.len() - 1) as u32;
    let mut draw = 0u32;
    for k in (0..7).rev() {
        let at = draw + (1 << k);
        let fits = at < draws;
        let clamped = if fits { at } else { draws };
        let start = starts[clamped as usize];
        if fits && start <= group {
            draw = at;
        }
    }
    draw
}

/// Each draw's first group and the grid's end, from the draws' groups.
fn starts(groups: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(groups.len() + 1);
    let mut total = 0;
    for &g in groups {
        out.push(total);
        total += g;
    }
    out.push(total);
    out
}

#[test]
fn a_group_finds_its_draw_past_draws_of_no_groups() {
    // Draws 0, 1, 3 and 5 are culled (no groups): groups 0-2 are draw 2's,
    // 3-4 draw 4's.
    let s = starts(&[0, 0, 3, 0, 2, 0]);
    assert_eq!(s, vec![0, 0, 0, 3, 3, 5, 5]);
    let found: Vec<u32> = (0..5).map(|g| search(&s, g)).collect();
    assert_eq!(found, vec![2, 2, 2, 4, 4]);
}

#[test]
fn every_group_of_a_long_run_finds_its_draw() {
    let groups: Vec<u32> = (0..128).map(|i| [1, 0, 3, 2, 0, 7][i % 6]).collect();
    let s = starts(&groups);
    for (d, &g) in groups.iter().enumerate() {
        for local in 0..g {
            assert_eq!(
                search(&s, s[d] + local),
                d as u32,
                "group {local} of draw {d}"
            );
        }
    }
}
