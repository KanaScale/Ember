# TP4 argument fixture

Two actual nodes from H20 SAVE `tp4-pull-observe-2026-11-29a`, rank 0:
the first table pull in batch 64 and the first push in batch 1. The observation
is reduced to the first registered input and a single synthetic graph container.
These files test argument/registration validation, not executable CUDA Graphs.
The original 64 graphs and 3,354 rows per rank are retained in the run archive.
