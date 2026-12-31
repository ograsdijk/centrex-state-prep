//! Graph search for independent blocks, and assignment of eigenvectors to labels.

use crate::matrix::Matrix;

/// Connected components of a symmetric adjacency matrix, each sorted.
pub fn components(adjacency: &[bool], n: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; n];
    let mut found = vec![];
    for start in 0..n {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut component = vec![start];
        let mut next = 0;
        while next < component.len() {
            let u = component[next];
            next += 1;
            for v in 0..n {
                if !seen[v] && adjacency[u * n + v] {
                    seen[v] = true;
                    component.push(v);
                }
            }
        }
        component.sort_unstable();
        found.push(component);
    }
    found
}

/// Column for each row that maximizes the summed overlap, as `linear_sum_assignment`.
///
/// If every row has its largest overlap in a different column that is the answer.
/// Otherwise it is found with shortest augmenting paths.
pub fn assign(overlap: &Matrix) -> Vec<usize> {
    let n = overlap.rows;
    let best: Vec<usize> = (0..n)
        .map(|i| {
            let row = overlap.row(i);
            (0..n).fold(0, |m, j| if row[j] > row[m] { j } else { m })
        })
        .collect();
    let mut taken = vec![false; n];
    if best
        .iter()
        .all(|&j| !std::mem::replace(&mut taken[j], true))
    {
        return best;
    }

    // Index 0 is a dummy row and column.
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; n + 1]);
    let (mut row_of, mut way) = (vec![0; n + 1], vec![0; n + 1]);
    for i in 1..=n {
        row_of[0] = i;
        let mut j0 = 0;
        let mut shortest = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = row_of[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cost = -overlap.row(i0 - 1)[j - 1] - u[i0] - v[j];
                if cost < shortest[j] {
                    shortest[j] = cost;
                    way[j] = j0;
                }
                if shortest[j] < delta {
                    delta = shortest[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[row_of[j]] += delta;
                    v[j] -= delta;
                } else {
                    shortest[j] -= delta;
                }
            }
            j0 = j1;
            if row_of[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let j1 = way[j0];
            row_of[j0] = row_of[j1];
            j0 = j1;
        }
    }
    let mut columns = vec![0; n];
    for j in 1..=n {
        columns[row_of[j] - 1] = j - 1;
    }
    columns
}
