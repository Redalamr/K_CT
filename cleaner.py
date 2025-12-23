import pandas as pd
import numpy as np
from shapely.geometry import Polygon
from shapely.affinity import translate, rotate
import math
import os
from joblib import Parallel, delayed
import time

# ==========================================
# 1. CONFIGURATION
# ==========================================
INPUT_PATH = r"C:\Users\redlam\Downloads\ct\submission_official.csv"
OUTPUT_PATH = r"C:\Users\redlam\Downloads\ct\submission_compressed.csv"

N_CORES = 8
ITERATIONS = 2000  # Iterations per problem

print(f"🗜️ GRAVITY COMPRESSOR (Bug Fixed)")
print(f"🚀 Goal: Smash score 1376 -> ~400")

# ==========================================
# 2. OFFICIAL GEOMETRY
# ==========================================
class ChristmasTree:
    def __init__(self):
        self.poly = Polygon([
            (0.0, 0.8), (0.125, 0.5), (0.0625, 0.5), (0.2, 0.25), (0.1, 0.25), 
            (0.35, 0.0), (0.075, 0.0), (0.075, -0.2), (-0.075, -0.2), (-0.075, 0.0), 
            (-0.35, 0.0), (-0.1, 0.25), (-0.2, 0.25), (-0.0625, 0.5), (-0.125, 0.5)
        ])

base_shape = ChristmasTree().poly

def get_poly(x, y, deg):
    return translate(rotate(base_shape, deg, origin=(0,0)), x, y)

def calculate_score(n, polys):
    min_x = min(p.bounds[0] for p in polys)
    max_x = max(p.bounds[2] for p in polys)
    min_y = min(p.bounds[1] for p in polys)
    max_y = max(p.bounds[3] for p in polys)
    side = max(max_x - min_x, max_y - min_y)
    return (side * side) / n

# ==========================================
# 3. PHYSICS ENGINE
# ==========================================
def compress_problem(group_data):
    # Unpack the tuple properly
    pid, df_group = group_data 
    
    ids = df_group['id'].values
    n = len(ids)
    
    # Parse data
    xs = df_group['x'].apply(lambda x: float(str(x).replace('s', ''))).values
    ys = df_group['y'].apply(lambda y: float(str(y).replace('s', ''))).values
    degs = df_group['deg'].apply(lambda d: float(str(d).replace('s', ''))).values
    
    best_score = float('inf')
    best_state = (xs.copy(), ys.copy(), degs.copy())
    
    gravity = 0.05
    repulsion = 0.5
    noise = 0.01
    
    current_polys = [get_poly(xs[i], ys[i], degs[i]) for i in range(n)]
    
    for step in range(ITERATIONS):
        # Gravity
        mean_x, mean_y = np.mean(xs), np.mean(ys)
        for i in range(n):
            dx, dy = mean_x - xs[i], mean_y - ys[i]
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > 0.001:
                xs[i] += (dx/dist) * gravity
                ys[i] += (dy/dist) * gravity
            xs[i] += np.random.uniform(-noise, noise)
            ys[i] += np.random.uniform(-noise, noise)
            degs[i] += np.random.uniform(-2.0, 2.0)

        # Collisions
        overlap_exists = False
        current_polys = [get_poly(xs[i], ys[i], degs[i]) for i in range(n)]
        
        for i in range(n):
            for j in range(i + 1, n):
                if current_polys[i].intersects(current_polys[j]):
                    overlap_exists = True
                    ci = current_polys[i].centroid
                    cj = current_polys[j].centroid
                    dx, dy = ci.x - cj.x, ci.y - cj.y
                    dist = math.sqrt(dx*dx + dy*dy)
                    if dist < 0.01: 
                        dx, dy = np.random.uniform(-1,1), np.random.uniform(-1,1)
                        dist = math.sqrt(dx*dx + dy*dy)
                    push_x = (dx/dist) * repulsion
                    push_y = (dy/dist) * repulsion
                    xs[i] += push_x
                    ys[i] += push_y
                    xs[j] -= push_x
                    ys[j] -= push_y
        
        if not overlap_exists:
            current_score = calculate_score(n, current_polys)
            if current_score < best_score:
                best_score = current_score
                best_state = (xs.copy(), ys.copy(), degs.copy())
                gravity *= 1.01 
            else:
                pass
        else:
            gravity *= 0.99
            
        noise *= 0.995
        repulsion *= 0.999
        
    bxs, bys, bdegs = best_state
    
    # Center
    final_polys = [get_poly(bxs[i], bys[i], bdegs[i]) for i in range(n)]
    min_x = min(p.bounds[0] for p in final_polys)
    max_x = max(p.bounds[2] for p in final_polys)
    min_y = min(p.bounds[1] for p in final_polys)
    max_y = max(p.bounds[3] for p in final_polys)
    cx, cy = (min_x + max_x)/2, (min_y + max_y)/2
    bxs -= cx
    bys -= cy
    
    final_score = calculate_score(n, [get_poly(bxs[i], bys[i], bdegs[i]) for i in range(n)])
    
    res = []
    for i in range(n):
        res.append({
            'id': ids[i],
            'x': f"s{bxs[i]:.10f}",
            'y': f"s{bys[i]:.10f}",
            'deg': f"s{bdegs[i]:.10f}",
            'score_impact': final_score
        })
    return res

# ==========================================
# 4. MAIN EXECUTION WITH TIMER
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(INPUT_PATH):
        print("❌ Input file not found.")
    else:
        df = pd.read_csv(INPUT_PATH)
        df['problem_num'] = df['id'].apply(lambda x: x.split('_')[0])
        groups = [(int(pid), group) for pid, group in df.groupby('problem_num')]
        groups.sort(key=lambda x: x[0]) 

        # ---------------------------------------------------------
        # A. CALIBRATION PHASE
        # ---------------------------------------------------------
        calibration_indices = [40, 45, 50] 
        calibration_tasks = [groups[i] for i in calibration_indices if i < len(groups)]
        
        print(f"\n⏱️ CALIBRATING TIME... (Running {len(calibration_tasks)} sample problems)")
        t0 = time.time()
        
        # FIX: Pass the tuple (n, g) explicitly
        calib_results = Parallel(n_jobs=N_CORES, verbose=0)(
            delayed(compress_problem)((n, g)) for n, g in calibration_tasks
        )
        
        t1 = time.time()
        duration = t1 - t0
        
        # FIX: Calculate complexity using len(g) where g is the dataframe
        total_N2 = sum([len(g)**2 for n, g in calibration_tasks])
        k = duration / total_N2 if total_N2 > 0 else 0
        
        remaining_tasks = [g for i, g in enumerate(groups) if i not in calibration_indices]
        # FIX: Calculate complexity for remaining using len(g[1]) because g is (n, df)
        remaining_N2 = sum([len(g[1])**2 for g in remaining_tasks])
        
        estimated_seconds = k * remaining_N2
        est_min = estimated_seconds / 60
        est_hr = est_min / 60
        
        print(f"   - Calibration took: {duration:.2f}s")
        print(f"   - Speed Constant (k): {k:.6f}")
        print(f"\n⏳ ESTIMATED TIME FOR FULL RUN: {est_hr:.1f} hours ({est_min:.0f} minutes)")
        print("-" * 60)
        
        # ---------------------------------------------------------
        # B. FULL RUN
        # ---------------------------------------------------------
        print(f"🚀 STARTING FULL COMPRESSION...")
        
        # FIX: Pass the tuple g which is already (n, df)
        main_results = Parallel(n_jobs=N_CORES, verbose=1)(
            delayed(compress_problem)(g) for g in remaining_tasks
        )
        
        all_results = calib_results + main_results
        
        total_score_est = 0
        all_rows = []
        for batch in all_results:
            total_score_est += batch[0]['score_impact']
            for row in batch:
                del row['score_impact']
                all_rows.append(row)
                
        final_df = pd.DataFrame(all_rows)
        final_df.sort_values('id', inplace=True)
        final_df.to_csv(OUTPUT_PATH, index=False)
        
        print(f"\n✅ COMPRESSION COMPLETE!")
        print(f"📊 New Total Score: {total_score_est:.2f}")
        print(f"💾 Saved to: {OUTPUT_PATH}")