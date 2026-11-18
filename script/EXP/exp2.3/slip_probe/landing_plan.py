"""Plan one receiving position from the union of all sampled lambda landings."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull


def enclosing_center(points):
    points = np.asarray(points, float)
    if not len(points) or not np.all(np.isfinite(points)):
        raise ValueError('landing points must be nonempty and finite')
    if len(points) >= 3 and np.linalg.matrix_rank(points-points[0]) == 2:
        boundary = points[ConvexHull(points).vertices]
    else:
        boundary = points
    center0 = (boundary.min(0)+boundary.max(0))*.5
    radius0 = float(np.linalg.norm(boundary-center0, axis=1).max())
    if radius0 < 1e-12:
        return center0, np.zeros(len(points))
    def constraint(v):
        return v[2]**2-np.sum((boundary-v[:2])**2, axis=1)
    result = minimize(lambda v: v[2], np.r_[center0, radius0+1e-8],
                      method='SLSQP', bounds=[(None,None),(None,None),(0,None)],
                      constraints=[dict(type='ineq',fun=constraint)],
                      options={'ftol':1e-13,'maxiter':1000})
    if not result.success:
        raise RuntimeError(f'landing enclosure optimization failed: {result.message}')
    center = result.x[:2]
    return center, np.linalg.norm(points-center, axis=1)


def plan_material(directory):
    directory = Path(directory)
    meta = json.loads((directory/'metadata.json').read_text())
    if meta['status'] != 'complete' or 'landing_preflight' not in meta:
        raise ValueError(f'{directory}: completed landing preflight required')
    with np.load(directory/'landing_crossings.npz') as data:
        points, lanes, masses = data['points_xz'], data['lane'], data['mass_kg']
    equations = np.asarray(meta['receiver_aperture_halfspaces_xz'])
    original_center = np.asarray(meta['target_pos'])[[0,2]]
    radius = float(np.min(-(equations[:,:2]@original_center+equations[:,2])/np.linalg.norm(equations[:,:2],axis=1)))
    if radius <= 0:
        raise ValueError(f'{directory}: target origin not inside receiver aperture')
    item = dict(material=meta['material']['material_name'], parameters=meta['material'],
                receiver_radius_m=radius, preflight_metadata=str((directory/'metadata.json').resolve()),
                preflight_hold_s=meta['hold_s_executed'],
                landing_plane_y_m=meta['landing_preflight'][0]['landing_plane_y_m'],
                coverage_ok=False, target_pos=None, lambda_lanes=[])
    if not len(points):
        item.update(reason='no sampled outflow; no informative receiving curve', max_radius_m=None)
        return item
    center, distances = enclosing_center(points)
    item.update(target_pos=[float(center[0]), meta['target_pos'][1], float(center[1])],
                max_radius_m=float(distances.max()),
                minimum_margin_m=float(radius-distances.max()),
                mass_fraction_covered=float(masses[distances<=radius+1e-8].sum()/masses.sum()))
    for lane, slip in enumerate(meta['slip_lengths_m']):
        chosen = lanes == lane
        amount = float(masses[chosen].sum())
        item['lambda_lanes'].append(dict(lambda_m=slip, crossing_count=int(chosen.sum()),
            first_crossing_mass_g=1000*amount,
            mass_fraction_covered=float(masses[chosen & (distances<=radius+1e-8)].sum()/amount) if amount else None,
            max_radius_m=float(distances[chosen].max()) if amount else None))
    item['coverage_ok'] = bool(distances.max() <= radius+1e-8)
    if not item['coverage_ok']:
        item['reason'] = 'one translated original cup cannot enclose all sampled lambda landings'
    return item


def write_plan(root, material_directories, output):
    plan = dict(version=1, coverage_requirement='all first downward crossing particle centers across every lambda',
                limitation='Finite preflight window and sampled plane crossings do not guarantee later capture; formal run must verify misses and overflow.',
                materials={})
    for directory in material_directories:
        item = plan_material(directory)
        plan['materials'][item['material']] = item
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    from receiver_plots import plot_landing_plan
    plot_landing_plan(output.parent, plan)
    return plan
