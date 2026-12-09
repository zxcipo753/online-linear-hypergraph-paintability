# Online vertex paintability of linear and uniform hypergraphs: guarded coupon strategies, nibble stage bounds, and hard-core barriers

Qian Peng and Peiwei Wu · Version 1.0.0 · December 10, 2026

Qian Peng is the corresponding author (qianpeng@student.unimelb.edu.au). [Qian Peng’s ORCID](https://orcid.org/0009-0009-2486-2485) · [Peiwei Wu’s ORCID](https://orcid.org/0009-0008-3096-1669)

[Read the manuscript](paper.pdf) · [TeX source](paper.tex) · [Citation metadata](CITATION.cff)

## Results

Write $r=s+1$ for the uniformity and $d$ for the maximum degree. In the batched correspondence game a vertex can receive several local tokens on a turn. The forbidden same-turn tuples on each edge form a matching. The ordinary paint number is bounded above by the batched correspondence paint number. The logarithmic upper bound for arbitrary linear hypergraphs of fixed rank at least three remains open.

| Result | Conclusion and scope |
| --- | --- |
| Theorem 1 | Every uniform hypergraph has batched correspondence paint number at most $\lceil[4(r(d-1)+1)]^{1/s}\rceil$, with arbitrary codegrees. |
| Theorem 2 | A linear hypergraph with an exact transversal has batched correspondence paint number at most $(1+o(1))(sd/\ln d)^{1/s}$. This includes linear $r$-partite $r$-graphs and allows Berge triangles. |
| Theorem 3 | Ordered guards permit exceptional edges on both sides of a partition. A coupon-tail condition gives a budget of $b+q_A$. The corollary on guarded batches proves the same guarantee for matching constraints. A connected triple system of Berge girth at least four has the required partition and no exact transversal. |
| Theorem 4 | A raw hard-core draw with the specified degree risk has sharp token cost of order $d^{1/s}(\ln d)^{1-1/s}$ on linear systems of Berge girth at least four. The paper also gives an arbitrary-sampler radius lower bound for exponential risks and a sharp $d^{-1/2}$ center-marginal bound for two-stage shrinking on a triple star. |
| Theorem 5 | On the regular hypertree the parallel nibble requires and can use order $\ln d$ stages to reach density of order $(\ln d/d)^{1/s}$. The finite bounds hold on full regular offers of sufficient incidence girth. |
| Theorem 6 | At any prescribed fixed Berge girth, examples of unbounded order have chromatic number, and hence paint number, at least $[(s/(s+1)-o(1))d/\ln d]^{1/s}$. |

The sampler, stage and certificate bounds in Theorems 4 and 5 apply to the procedures specified there. Theorem 6 is a lower bound on the game itself.

## Building and checking

Compile the self-contained source with Tectonic. The release uses Tectonic 0.17.0 and a fixed build timestamp so that a rebuild can reproduce the PDF byte for byte.

~~~sh
SOURCE_DATE_EPOCH=1796860800 tectonic paper.tex
~~~

Run the verifier with Python 3.8 or later. It uses the standard library and writes the summary beside the script. To compare a fresh run with the release summary, use a separate destination.

~~~sh
python3 verify_hypergraph_paintability.py --output reproduced.json
cmp verification_summary.json reproduced.json
~~~

The exact checks enumerate adaptive coupon games, edge-risk inequalities, Shearer polynomial identities and clique updates, exceptional-edge matchings, residual constraints, and small painting games. They also test a binary incidence lift and compare a finite tree recursion with direct enumeration. The JSON distinguishes rational or exhaustive checks from finite floating-point evaluations. The asymptotic theorems have analytic proofs in the manuscript.

The release tarball contains the manuscript, source, verifier, its JSON output, this README, citation and deposit metadata, and the license. The detached checksum list covers these eight files and the archive. From the release directory, check it with the following command.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The manuscript is licensed under CC BY 4.0 and the verifier under the MIT License. [License terms](LICENSE)
