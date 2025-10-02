import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import pandas as pd

# Given data
c = 200  # chord length in mm
t_max = 28  # maximum thickness in mm
E_Y = 70e3  # Young's modulus in MPa (70 GPa)
nu = 0.33  # Poisson's ratio

# Coordinate points from the table
coordinates = np.array([
    [200, 0.294],
    [180, 3.37801],
    [160, 6.12061],
    [140, 8.54912],
    [120, 10.6479],
    [100, 12.3527],
    [80, 13.5404],
    [60, 14.004],
    [40, 13.3876],
    [20, 10.9265],
    [20, -10.9265],
    [40, -13.3876],
    [60, -14.004],
    [80, -13.5404],
    [100, -12.3527],
    [120, -10.6479],
    [140, -8.54912],
    [160, -6.12061],
    [180, -3.37801],
    [200, -0.294]
])

n_points = len(coordinates)
print("="*80)
print("NACA 00xx AIRFOIL STRUCTURAL ANALYSIS")
print("="*80)
print(f"\nGiven Parameters:")
print(f"Chord length (c): {c} mm")
print(f"Maximum thickness (t_max): {t_max} mm")
print(f"Young's modulus (E_Y): {E_Y} MPa")
print(f"Poisson's ratio (ν): {nu}")
print(f"Number of boom points: {n_points}")

# ============================================================================
# PART (a): BOOM AREAS CALCULATION
# ============================================================================
print("\n" + "="*80)
print("PART (a): BOOM AREA IDEALIZATION")
print("="*80)

# Calculate panel lengths and properties
def calculate_panel_length(p1, p2):
    """Calculate distance between two points"""
    return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

# For idealization, we need to distribute the skin area to booms
# Assume uniform skin thickness t_skin
t_skin = 1.0  # mm (assumed)

# Calculate boom areas based on adjacent panels
# For bending about e2, stress σ11 ∝ X1
boom_areas = []
boom_x1_coords = []
boom_x3_coords = []

print(f"\nAssumed skin thickness: {t_skin} mm")
print("\nBoom Area Calculation:")
print(f"{'S.No':<6} {'X1 (mm)':<10} {'X3 (mm)':<10} {'Panel 1':<10} {'Panel 2':<10} {'A_boom (mm²)':<15}")
print("-"*80)

for i in range(n_points):
    x1 = coordinates[i, 0]
    x3 = coordinates[i, 1]
    
    # Get adjacent panels
    prev_idx = (i - 1) % n_points
    next_idx = (i + 1) % n_points
    
    # Panel lengths
    L1 = calculate_panel_length(coordinates[prev_idx], coordinates[i])
    L2 = calculate_panel_length(coordinates[i], coordinates[next_idx])
    
    # For bending about e2 axis, boom area formula:
    # A_boom = t_skin * (L1/2 + L2/2) for symmetric distribution
    # With stress ratio correction: (σ_panel_avg / σ_boom)
    
    # Simplified: A_boom = t_skin * (L1 + L2) / 2
    A_boom = t_skin * (L1 + L2) / 2
    
    boom_areas.append(A_boom)
    boom_x1_coords.append(x1)
    boom_x3_coords.append(x3)
    
    print(f"{i+1:<6} {x1:<10.3f} {x3:<10.5f} {L1:<10.4f} {L2:<10.4f} {A_boom:<15.4f}")

boom_areas = np.array(boom_areas)
boom_x1_coords = np.array(boom_x1_coords)
boom_x3_coords = np.array(boom_x3_coords)

# Create table for output
boom_table = pd.DataFrame({
    'S.No': range(1, n_points + 1),
    'X1 (mm)': boom_x1_coords,
    'X3 (mm)': boom_x3_coords,
    'A_boom (mm²)': boom_areas
})

print(f"\nTotal boom area: {np.sum(boom_areas):.4f} mm²")

# ============================================================================
# PART (b): CENTROID AND SECOND MOMENT OF AREA
# ============================================================================
print("\n" + "="*80)
print("PART (b): CENTROID AND SECOND MOMENT OF AREA")
print("="*80)

# Calculate centroid
sum_A = np.sum(boom_areas)
sum_A_x1 = np.sum(boom_areas * boom_x1_coords)
sum_A_x3 = np.sum(boom_areas * boom_x3_coords)

x1_bar = sum_A_x1 / sum_A
x3_bar = sum_A_x3 / sum_A

print(f"\nCentroid location:")
print(f"X̄₁ = {x1_bar:.4f} mm")
print(f"X̄₃ = {x3_bar:.4f} mm")

# Calculate second moment of area about centroid
I22 = np.sum(boom_areas * (boom_x1_coords - x1_bar)**2)
I33 = np.sum(boom_areas * (boom_x3_coords - x3_bar)**2)
I23 = np.sum(boom_areas * (boom_x1_coords - x1_bar) * (boom_x3_coords - x3_bar))

print(f"\nSecond moments of area (about centroid):")
print(f"I₂₂ = {I22:.2f} mm⁴")
print(f"I₃₃ = {I33:.2f} mm⁴")
print(f"I₂₃ = {I23:.2f} mm⁴")

# ============================================================================
# PART (c): PLOT IDEALIZED AIRFOIL SECTION
# ============================================================================
print("\n" + "="*80)
print("PART (c): AIRFOIL VISUALIZATION")
print("="*80)

fig, ax = plt.subplots(1, 1, figsize=(12, 6))

# Plot airfoil outline
closed_coords = np.vstack([coordinates, coordinates[0]])
ax.plot(closed_coords[:, 0], closed_coords[:, 1], 'b-', linewidth=2, label='Airfoil outline')

# Plot boom locations with circles proportional to boom area
max_boom_area = np.max(boom_areas)
for i in range(n_points):
    radius = 1.5 * np.sqrt(boom_areas[i] / max_boom_area)  # Scale for visibility
    circle = Circle((boom_x1_coords[i], boom_x3_coords[i]), radius, 
                    color='red', alpha=0.6, zorder=3)
    ax.add_patch(circle)

# Plot panels between booms
for i in range(n_points):
    next_idx = (i + 1) % n_points
    ax.plot([boom_x1_coords[i], boom_x1_coords[next_idx]], 
            [boom_x3_coords[i], boom_x3_coords[next_idx]], 
            'g-', linewidth=1, alpha=0.5)

# Mark centroid
ax.plot(x1_bar, x3_bar, 'kx', markersize=15, markeredgewidth=3, label='Centroid')

ax.set_xlabel('X₁ (mm)', fontsize=12)
ax.set_ylabel('X₃ (mm)', fontsize=12)
ax.set_title('Idealized NACA Airfoil Section with Boom Locations', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.axis('equal')
ax.legend()
plt.tight_layout()
plt.savefig('airfoil_idealization.png', dpi=300, bbox_inches='tight')
print("\nAirfoil plot saved as 'airfoil_idealization.png'")

# ============================================================================
# PART (d): SHEAR FLOW CALCULATION
# ============================================================================
print("\n" + "="*80)
print("PART (d): SHEAR FLOW ANALYSIS")
print("="*80)

# Shear force location: x = c/4 = 50 mm
x_shear = c / 4
print(f"\nShear force applied at x = c/4 = {x_shear} mm")

# Assume a shear force S3 = 500 N (example value)
S3 = 500  # N (assumed for calculation)
print(f"Assumed shear force S₃ = {S3} N (in e₃ direction)")

# (i) Calculate baseline shear flow (starting from panel 20→1 with qb = 0)
print("\n(i) BASELINE SHEAR FLOW CALCULATION:")
print(f"{'Panel':<10} {'From':<6} {'To':<6} {'Length':<10} {'q_b=q_b0':<12} {'q_b':<12}")
print("-"*70)

q_baseline = np.zeros(n_points)
q_b0 = np.zeros(n_points)

# Start from boom 20 (index 19, where panel 20→1 has qb = 0)
start_boom = 19  # Panel from boom 20 to boom 1

for i in range(n_points):
    current_boom = (start_boom + i) % n_points
    next_boom = (current_boom + 1) % n_points
    
    # Panel length
    panel_length = calculate_panel_length(coordinates[current_boom], coordinates[next_boom])
    
    # Calculate shear flow for this panel
    # q = q_b0 - (S3/I22) * sum(A_boom * x1_relative)
    if i == 0:
        # First panel (20→1): q_b0 = 0
        q_b0[current_boom] = 0
    else:
        # Accumulate contribution from previous boom
        prev_boom = (current_boom - 1) % n_points
        q_b0[current_boom] = q_b0[prev_boom] - (S3 / I22) * boom_areas[current_boom] * (boom_x1_coords[current_boom] - x1_bar)
    
    q_baseline[current_boom] = q_b0[current_boom]
    
    print(f"{current_boom+1}→{next_boom+1:<5} {current_boom+1:<6} {next_boom+1:<6} {panel_length:<10.4f} {0 if i==0 else q_b0[prev_boom]:<12.6f} {q_baseline[current_boom]:<12.6f}")

# (ii) Calculate actual shear flow using moment equilibrium
print("\n(ii) ACTUAL SHEAR FLOW (with moment equilibrium):")

# For closed section, need to add constant q0 to satisfy moment equilibrium
# Sum of moments about any point = 0
# For the shear center calculation, we sum moments about the centroid

# Calculate moment arms for each panel
total_moment_baseline = 0
total_moment_q0 = 0

for i in range(n_points):
    next_idx = (i + 1) % n_points
    
    # Panel midpoint
    x_mid = (boom_x1_coords[i] + boom_x1_coords[next_idx]) / 2 - x1_bar
    y_mid = (boom_x3_coords[i] + boom_x3_coords[next_idx]) / 2 - x3_bar
    
    # Panel vector
    dx = boom_x1_coords[next_idx] - boom_x1_coords[i]
    dy = boom_x3_coords[next_idx] - boom_x3_coords[i]
    panel_length = np.sqrt(dx**2 + dy**2)
    
    # Moment arm (perpendicular distance from centroid to panel)
    # Using cross product: r × F
    moment_arm = abs(x_mid * dy - y_mid * dx) / panel_length
    
    # Contribution to moment
    total_moment_baseline += q_baseline[i] * moment_arm * panel_length
    total_moment_q0 += moment_arm * panel_length

# Applied moment from shear force
M_applied = S3 * (x_shear - x1_bar)

# Solve for q0
q0 = (M_applied - total_moment_baseline) / total_moment_q0

print(f"\nConstant shear flow correction: q₀ = {q0:.6f} N/mm")

# Actual shear flow
q_actual = q_baseline + q0

print(f"\n{'Panel':<10} {'q_baseline':<15} {'q₀':<15} {'q_actual':<15}")
print("-"*60)
for i in range(n_points):
    next_idx = (i + 1) % n_points
    print(f"{i+1}→{next_idx+1:<5} {q_baseline[i]:<15.6f} {q0:<15.6f} {q_actual[i]:<15.6f}")

# Display specific panels requested
print("\n" + "="*60)
print("REQUESTED PANELS:")
print("="*60)
print(f"{'Panel':<10} {'q_b = q_b0':<15} {'q':<15}")
print("-"*40)
print(f"{'1 → 2':<10} {q_b0[0]:<15.6f} {q_actual[0]:<15.6f}")
print(f"{'2 → 3':<10} {q_b0[1]:<15.6f} {q_actual[1]:<15.6f}")
print(f"{'20 → 1':<10} {q_b0[19]:<15.6f} {q_actual[19]:<15.6f}")

# ============================================================================
# (iii) VISUALIZE SHEAR FLOW
# ============================================================================
print("\n(iii) SHEAR FLOW VISUALIZATION:")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Airfoil with shear flow arrows
ax1.plot(closed_coords[:, 0], closed_coords[:, 1], 'b-', linewidth=2)

# Draw shear flow arrows
for i in range(n_points):
    next_idx = (i + 1) % n_points
    
    # Panel midpoint
    x_mid = (boom_x1_coords[i] + boom_x1_coords[next_idx]) / 2
    y_mid = (boom_x3_coords[i] + boom_x3_coords[next_idx]) / 2
    
    # Panel direction
    dx = boom_x1_coords[next_idx] - boom_x1_coords[i]
    dy = boom_x3_coords[next_idx] - boom_x3_coords[i]
    length = np.sqrt(dx**2 + dy**2)
    
    # Normalize and scale by shear flow magnitude
    scale = abs(q_actual[i]) / np.max(np.abs(q_actual)) * 5
    arrow_dx = (dx / length) * scale
    arrow_dy = (dy / length) * scale
    
    # Color based on magnitude
    color = 'red' if q_actual[i] > 0 else 'blue'
    ax1.arrow(x_mid, y_mid, arrow_dx, arrow_dy, 
             head_width=2, head_length=1.5, fc=color, ec=color, alpha=0.7)

ax1.plot(x1_bar, x3_bar, 'kx', markersize=15, markeredgewidth=3)
ax1.set_xlabel('X₁ (mm)', fontsize=12)
ax1.set_ylabel('X₃ (mm)', fontsize=12)
ax1.set_title('Shear Flow Distribution (Arrow length ∝ magnitude)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.axis('equal')

# Plot 2: Shear flow magnitude
panel_numbers = [f"{i+1}→{(i+1)%n_points+1}" for i in range(n_points)]
colors = ['red' if q > 0 else 'blue' for q in q_actual]
ax2.bar(range(n_points), q_actual, color=colors, alpha=0.7)
ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
ax2.set_xlabel('Panel Number', fontsize=12)
ax2.set_ylabel('Shear Flow q (N/mm)', fontsize=12)
ax2.set_title('Shear Flow Magnitude by Panel', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_xticks(range(0, n_points, 2))
ax2.set_xticklabels([panel_numbers[i] for i in range(0, n_points, 2)], rotation=45)

plt.tight_layout()
plt.savefig('shear_flow_visualization.png', dpi=300, bbox_inches='tight')
print("Shear flow visualization saved as 'shear_flow_visualization.png'")

# ============================================================================
# PART (e): BONUS - FUNDAMENTAL FLAWS/DIFFICULTIES
# ============================================================================
print("\n" + "="*80)
print("PART (e): BONUS - FUNDAMENTAL FLAWS IN IDEALIZATION")
print("="*80)

print("""
1. DISCRETIZATION ERROR:
   - The continuous skin is replaced by discrete booms
   - Stress distribution within panels is assumed uniform
   - Loss of accuracy in regions with high stress gradients
   - Number of booms affects accuracy (more booms = better approximation)

2. SHEAR LAG EFFECTS:
   - Assumption: Plane sections remain plane (Bernoulli-Euler)
   - Reality: Shear deformation causes "shear lag" in wide panels
   - Stress is not linear across the section width
   - More significant in thin-walled structures with wide flanges

3. LOCAL BUCKLING:
   - Idealization ignores local buckling of skin panels
   - Thin panels between booms may buckle under compression
   - Effective width concept needed for post-buckling behavior
   - Critical for thin-walled aerospace structures

4. STRESS CONCENTRATION:
   - Point loads at boom locations create stress concentrations
   - Real structures have continuous stress distribution
   - Requires local reinforcement in practice

5. MATERIAL NONLINEARITY:
   - Assumes linear elastic behavior
   - Yielding and plastic deformation not captured
   - Important for ultimate load analysis

6. CONNECTION STIFFNESS:
   - Assumes rigid connection between skin and booms
   - Real connections (rivets, welds) have finite stiffness
   - Can affect load distribution

PRACTICAL IMPLICATIONS:
   - Use safety factors to account for idealization errors
   - Validate with finite element analysis or testing
   - Increase boom density in critical regions
   - Consider more advanced methods for accurate design
""")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("\nSummary:")
print(f"  - Total boom area: {np.sum(boom_areas):.4f} mm²")
print(f"  - Centroid: ({x1_bar:.4f}, {x3_bar:.4f}) mm")
print(f"  - Second moment I₂₂: {I22:.2f} mm⁴")
print(f"  - Shear flow correction q₀: {q0:.6f} N/mm")
print(f"  - Max shear flow: {np.max(q_actual):.6f} N/mm")
print(f"  - Min shear flow: {np.min(q_actual):.6f} N/mm")

plt.show()