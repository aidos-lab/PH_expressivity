from itertools import product
import networkx as nx
from typing import Any
from multiset import FrozenMultiset


def check_graph_isomorphism(G: nx.Graph, G_prime: nx.Graph, vertex_tuple: tuple[Any, ...],
                            vertex_tuple_prime: tuple[Any, ...]) -> bool:
    """
    Given graphs G and G' and two vertex tuples v, v', check if G[v] is isomorphic to G'[v']
    given the map vertex_tuple[i] -> vertex_tuple_prime[i].
    """
    sG_1 = G.subgraph(vertex_tuple)
    sG_2 = G_prime.subgraph(vertex_tuple_prime)
    node_morphism = dict()
    for idx, node in enumerate(vertex_tuple):
        if node not in node_morphism:
            node_morphism[node] = vertex_tuple_prime[idx]
        else:
            # We have already assigned a value to this node, so we check if the value is the same
            if node_morphism[node] != vertex_tuple_prime[idx]:
                return False
    # Now we check the condition on morphism:
    # Injectivity: If two nodes are mapped to the same node, then the nodes must be the same
    used_nodes = set()
    for node in node_morphism.keys():
        if node_morphism[node] in used_nodes:
            return False
        used_nodes.add(node_morphism[node])
    # Surjectivity: By definition, the map is surjective.
    # Technical condition on graph morphism: edges go to edges
    for edge in sG_1.edges:
        if (node_morphism[edge[0]], node_morphism[edge[1]]) not in sG_2.edges:
            return False
    # Build the inverse morphism
    node_morphism_inverse = {v: k for k, v in node_morphism.items()}
    for edge in sG_2.edges:
        if (node_morphism_inverse[edge[0]], node_morphism_inverse[edge[1]]) not in sG_1.edges:
            return False
    return True


def phi(vertex_tuple: tuple[Any], w: Any, j: int) -> tuple[Any]:
    """
    Given a vertex tuple, a node w, and an integer j, return the vertex tuple with the j-th element replaced by w.
    """
    return tuple(vertex_tuple[:j] + (w,) + vertex_tuple[j + 1:])


def same_partitioning(col_1: dict[tuple[Any, ...], int], col_2: dict[tuple[Any, ...], int]) -> bool:
    """
    Given two colourings, check if they generate the same partitioning of tuples.
    """
    partitioning_1 = dict()
    partitioning_2 = dict()
    for vertex_tuple, color in col_1.items():
        if color not in partitioning_1:
            partitioning_1[color] = {vertex_tuple}
        else:
            partitioning_1[color].add(vertex_tuple)
    for vertex_tuple, color in col_2.items():
        if color not in partitioning_2:
            partitioning_2[color] = {vertex_tuple}
        else:
            partitioning_2[color].add(vertex_tuple)
    # Now we check we have the same partitioning
    associated_colors = dict()
    for vertex_tuple, color in col_1.items():
        associated_colors[color] = col_2[vertex_tuple]
    # Now, for each colour, we check if the associated partitions are the same
    for color, associated_color in associated_colors.items():
        if partitioning_1[color] != partitioning_2[associated_color]:
            return False
    # If we reach this point, the partitioning is the same because the associated partitions are the same for each
    # colour.
    return True


def FWL(G: nx.Graph, k: int, fwl_colors: "FWLColours") -> dict[tuple[Any, ...], int]:
    """
    Given a graph G, an integer k, and a FWLColours object, return the k-FWL colouring of G using the object FWLColours.
    FWLColours is a class that keeps track of the colourings of the graphs computed with the FWL algorithm, and thus
    the hash maps of the algorithm are consistent among different calls of the FWL algorithm for different graphs.
    Parameters
    ----------
    G : nx.Graph
    k : int
    fwl_colors : FWLColours

    Returns the k-FWL colouring of G, where the colouring is a dictionary with keys being the vertex tuples of G and
    values being the colours assigned to the vertex tuples.
    -------

    """
    assert k >= 1
    vertex_tuples = list(product(G.nodes, repeat=k))
    colouring = fwl_colors.initialize(G, vertex_tuples, k)
    it = 1
    while True:
        colouring[it] = dict()
        for vertex_tuple in vertex_tuples:
            tuple_color = colouring[it - 1][vertex_tuple]
            neighbor_tuple_colours = FrozenMultiset([tuple([
                colouring[it - 1][phi(vertex_tuple, w, j)] for j in range(k)
            ]) for w in G.nodes])
            colouring[it][vertex_tuple] = fwl_colors.injective_map(tuple_color, neighbor_tuple_colours)
        if same_partitioning(colouring[it], colouring[it - 1]):
            break
        it += 1
    return colouring[it]


class FWLColours:
    """
    Class that keeps track of the colourings of the graphs computed with the FWL algorithm, and thus
    the hash maps of the algorithm are consistent among different calls of the FWL algorithm called with different
    graphs but same FWLColours object.
    """
    def __init__(self):
        self.current_color_injection = 0
        self.historic_colouring = {0: dict()}
        self._injective_map = dict()

    def initialize(self, G: nx.Graph, vertex_tuples: list[tuple[Any, ...]], k: int) -> (
            dict)[int, dict[tuple[Any, ...], int]]:
        """
        Given a graph G, a list of vertex tuples, and an integer k, initialize the k-FWL algorithm colours.
        """
        colouring = {0: dict()}
        assert k >= 1
        for vertex_tuple in vertex_tuples:
            for set_vertex_tuple, G_prime in self.historic_colouring[0].keys():
                if check_graph_isomorphism(G, G_prime, vertex_tuple, set_vertex_tuple):
                    colouring[0][vertex_tuple] = self.historic_colouring[0][(set_vertex_tuple, G_prime)]
                    break
            if vertex_tuple not in colouring[0]:
                # If the vertex tuple is not isomorphic to any other vertex tuple, assign a new colour
                self.historic_colouring[0][(vertex_tuple, G)] = self.current_color_injection
                colouring[0][vertex_tuple] = self.current_color_injection
                self.current_color_injection += 1
        return colouring

    def injective_map(self, tuple_color: int, neighbor_colours: FrozenMultiset):
        """
        Injective map of the FWL algorithm.
        """
        if (tuple_color, neighbor_colours) not in self._injective_map:
            self._injective_map[(tuple_color, neighbor_colours)] = self.current_color_injection
            self.current_color_injection += 1
        return self._injective_map[(tuple_color, neighbor_colours)]
