"""Exact graph unions and immutable forecast-tree reuse, scoped to a process.

No occupied edge is dropped, no horizon is shortened and no distance is
approximated. Install only after trajectory/constraint parity has been checked.
"""
from collections import OrderedDict
import hashlib
import weakref
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from src.unstructured_v1.geometry import GridGraph
from src.stage3d.occupancy import CachedOccupancy

_turn = GridGraph.turn_successors
_tree = CachedOccupancy.tree
_update = CachedOccupancy.update
_matrices = OrderedDict()
_trees = OrderedDict()
_tree_bytes = 0
_enabled = False
_stats = dict(turn_calls=0,matrix_builds=0,shared_tree_hits=0,shared_tree_misses=0)


def successors(graph, ids, max_turn=np.deg2rad(65)):
    ids=np.asarray(ids,int)
    if not len(ids): return np.empty(0,int)
    _stats['turn_calls']+=1
    angle=round(float(max_turn),10); key=(weakref.ref(graph),angle)
    matrix=_matrices.get(key)
    if matrix is None:
        # Reuse the original, identically rounded angle/zero-edge table. Only
        # the union operation changes from Python lists + sorting to bool CSR.
        if angle not in graph._turn_tables: _turn(graph,np.array([0]),max_turn)
        table=graph._turn_tables[angle]
        lengths=np.fromiter((len(row) for row in table),dtype=np.int64,count=len(table))
        following=np.concatenate([np.asarray(row,dtype=np.int64) for row in table])
        incoming=np.repeat(np.arange(len(table)),lengths)
        matrix=csr_matrix((np.ones(len(following),bool),(following,incoming)),
                          shape=(len(table),len(table)),dtype=bool)
        _matrices[key]=matrix;_stats['matrix_builds']+=1
        if len(_matrices)>16:_matrices.popitem(last=False)
    else:_matrices.move_to_end(key)
    active=np.zeros(matrix.shape[1],bool);active[ids]=True
    return np.flatnonzero(matrix@active).astype(int)


def update(occupancy,belief):
    if not np.array_equal(occupancy.active,belief.active):
        occupancy._local_forecast_signatures={}
    return _update(occupancy,belief)


def tree(occupancy,tick):
    global _tree_bytes
    tick=int(tick);period=occupancy.cfg['target_period_steps']
    switches=tick//period-occupancy.tick//period;phase=tick%period
    relative=(switches,phase)
    if relative in occupancy.relative_trees:
        occupancy.cache_hits+=1
        return occupancy.relative_trees[relative]
    ids=occupancy.predict_ids(tick)
    if not len(ids):
        occupancy.relative_trees[relative]=None
        return None
    signatures=getattr(occupancy,'_local_forecast_signatures',None)
    if signatures is None:
        signatures={};occupancy._local_forecast_signatures=signatures
    if switches not in signatures:
        signatures[switches]=hashlib.sha256(ids.tobytes()).digest()
    key=(weakref.ref(occupancy.graph),signatures[switches],phase,period)
    cached=_trees.get(key)
    if cached is not None:
        value,size=cached;_trees.move_to_end(key);_stats['shared_tree_hits']+=1
    else:
        points=occupancy.graph.positions(ids,phase/period)
        value=cKDTree(points);size=value.data.nbytes+value.indices.nbytes+value.size*128
        _stats['shared_tree_misses']+=1
        _trees[key]=(value,size);_tree_bytes+=size
        while len(_trees)>512 or _tree_bytes>64*2**20:
            _,(_,removed)=_trees.popitem(last=False);_tree_bytes-=removed
    occupancy.relative_trees[relative]=value
    return value


def install():
    global _enabled
    if _enabled:return
    GridGraph.turn_successors=successors
    CachedOccupancy.update=update
    CachedOccupancy.tree=tree
    _enabled=True


def uninstall():
    global _enabled
    GridGraph.turn_successors=_turn;CachedOccupancy.update=_update;CachedOccupancy.tree=_tree
    _enabled=False


def stats():
    return dict(_stats,tree_cache_estimated_mb=_tree_bytes/2**20,trees=len(_trees),matrices=len(_matrices))
