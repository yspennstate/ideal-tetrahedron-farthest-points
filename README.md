# Farthest points from the edges of an ideal tetrahedron

[Paper (PDF)](main.pdf)

Yitzchak Shmalo, December 2026.

DOI: https://doi.org/10.5281/zenodo.24828468

Duchesne and Simon asked how many points of a hyperbolic simplex can locally or globally maximize the distance to its
m-skeleton, and where these points lie. The paper answers this for ideal tetrahedra and their edges. The answer
depends only on the link triangle seen from an ideal vertex. An acute link gives four, two or one maximizers, all
global, according as one, two or three of its sides are longest, and the maximal distance d satisfies
cosh^2 d = 4 sin^2(a) / (4 sin^2(a) - 1), where a is the largest angle. A right link gives four maximizers, an obtuse
isosceles link eight, and an obtuse scalene link four global and four or eight local maximizers, according to an
explicit inequality. For disphenoids this gives four global maximizers when the faces are scalene.

## Files

- `main.tex`, `main.pdf`: the paper.
- `code/ideal_tet.py`: the tetrahedron in the upper half-space model and the distance to its six edges.
- `code/fo_test.py`: candidate maximizers by multistart Nelder-Mead.
- `code/check_candidates.py`: local test of each candidate (constrained maximization in small balls) and the counts
  predicted by the theorem. Output: `code/check_candidates_200_3.out` (`python3 check_candidates.py 200 3`).

The scripts need Python 3 with NumPy and SciPy. Run them from the `code` folder.

## License

Text: CC BY 4.0. Code: MIT.
