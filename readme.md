# On the Expressivity of Persistent Homology in Graph Learning

This is the GitHub repository for the paper *On the Expressivity of Persistent Homology in Graph Learning*. In it, we study the theoretical and empirical expressivity of **persistent homology**, a topological data analysis method extract topological information from different kind of shapes like point clouds or graphs.

## Getting started

The code was tested on Ubuntu 22.04.4 LTS with the 6.5.0-28-generic Linux kernel using a `conda` environment on Python 3.10 with the packages listed in the root `requirements.txt` file.


### Executing the code

To perform the BREC experiments, use the script `BREC_experiments.py`. To perform the classification experiments, use the script `classification_tasks.py`. To perform the three non-BREC expressivity experiments (cubic, regular, and Cayley graphs), use the script `simple_isomorphism_experiments.py`. Finally, to perform the graph properties prediction experiments for `ogbg-molhiv`, use the code `property_prediction_experiments.py`. To perform the graph properties prediction experiments for the random graph property prediction, use the code `predict_diameter_random_graphs.py`. All the scripts have execution instructions that can be accesed by executing them with the console flag `-h`. The easiest way to perform the experiments in all the cases is using the flag `-a`, that executes all the experiments without the need of specifying specific parameters about the datasets and filtrations. Once the experiments are performed, the tables from the paper can be generated using the flag `-t` on the same scripts except for the `predict_diameter_random_graphs-py` script.

## Acknowledgments

This paper was motivated in large parts by discussions with participants of the BIRS 2022 Workshop
on ‘Deep Exploration of Non-Euclidean Data with Geometric and Topological Representation
Learning.’ The authors are also indebted to Leslie O’Bray for comments and discussions that helped
substantially improve the main arguments of the paper. Finally, the authors are grateful for the
stimulating discussions with the anonymous reviewers and the area chair, who believed in the merits
of this work. Rubén Ballester was supported by the Ministry of Science, Innovation and Universities
through projects PID2019-105093GB-I00, PID2020-117971GB-C22, and PID2022-136436NB-I00
and through the FPU contract FPU21/00968, and by the Departament de Recerca i Universitats de la
Generalitat de Catalunya (2021 SGR 00697). Bastian Rieck was partially supported by the Bavarian
state government with funds from the Hightech Agenda Bavaria. This work has received funding
from the Swiss State Secretariat for Education, Research, and Innovation (SERI). The funders had no
role in the preparation of the manuscript or the decision to publish.

## Citation
```bibtex
@inproceedings{
ballester2024on,
title={On the Expressivity of Persistent Homology in Graph Learning},
author={Rub{\'e}n Ballester and Bastian Rieck},
booktitle={The Third Learning on Graphs Conference},
year={2024},
url={https://openreview.net/forum?id=phs5A7bUPA}
}
```