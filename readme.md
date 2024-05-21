# On the Expressivity of Persistent Homology in Graph Learning

This is the GitHub repository for the paper *On the Expressivity of Persistent Homology in Graph Learning*. In it, we study the theoretical and empirical expressivity of **persistent homology**, a topological data analysis method extract topological information from different kind of shapes like point clouds or graphs.

## Getting started

The code was tested on Ubuntu 22.04.4 LTS with the 6.5.0-28-generic Linux kernel using a `conda` environment on Python 3.10 with the packages listed in the root `requirements.txt` file.


### Executing the code

To perform the BREC experiments, use the script `BREC_experiments.py`. To perform the classification experiments, use the script `classification_tasks.py`. To perform the three non-BREC expressivity experiments (cubic, regular, and Cayley graphs), use the script `simple_isomorphism_experiments.py`. Finally, to perform the graph properties prediction experiments for `ogbg-molhiv`, use the code `property_prediction_experiments.py`. To perform the graph properties prediction experiments for the random graph property prediction, use the code `predict_diameter_random_graphs.py`. All the scripts have execution instructions that can be accesed by executing them with the console flag `-h`. The easiest way to perform the experiments in all the cases is using the flag `-a`, that executes all the experiments without the need of specifying specific parameters about the datasets and filtrations. Once the experiments are performed, the tables from the paper can be generated using the flag `-t` on the same scripts except for the `predict_diameter_random_graphs-py` script.

## Acknowledgments

Not available yet to preserve anonymity in the review process.


## Citation
```bibtex
Not available yet.
```