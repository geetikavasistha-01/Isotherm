import logging
import pulp
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

def optimize_intervention_placement(
    candidates: List[Dict[str, Any]],
    budget_limit: float,
    area_limit: float
) -> Dict[str, Any]:
    """Solves the binary knapsack problem to find the optimal set of interventions.
    
    Optimizes which candidate zones to select to maximize overall cooling impact
    subject to total cost and total area constraints.
    
    Args:
        candidates: List of dictionaries. Each candidate must have:
            - 'id': unique identifier (int/str)
            - 'name': human-readable name
            - 'cost': total cost of intervention
            - 'area': total area of intervention
            - 'cooling_impact': absolute temperature reduction (e.g. positive value representing cooling)
            - 'intervention_type': greening, cool_roof, etc.
        budget_limit: Maximum allowed budget
        area_limit: Maximum allowed area
        
    Returns:
        dict: Optimization results containing selections, total cost, total area, total cooling, and status.
    """
    logger.info(f"Running PuLP optimizer on {len(candidates)} candidates. Budget Limit = {budget_limit}, Area Limit = {area_limit}...")
    
    if not candidates:
        return {
            'status': 'No Candidates',
            'selections': [],
            'total_cost': 0.0,
            'total_area': 0.0,
            'total_cooling': 0.0
        }
        
    # 1. Create optimization problem
    prob = pulp.LpProblem("Urban_Heat_Mitigation_Optimization", pulp.LpMaximize)
    
    # 2. Define decision variables (binary: 1 if selected, 0 otherwise)
    x = {}
    for c in candidates:
        c_id = c['id']
        x[c_id] = pulp.LpVariable(f"select_{c_id}", cat=pulp.LpBinary)
        
    # 3. Define objective function: Maximize total cooling impact
    prob += pulp.lpSum(x[c['id']] * c['cooling_impact'] for c in candidates), "Total_Cooling_Objective"
    
    # 4. Define constraints
    prob += pulp.lpSum(x[c['id']] * c['cost'] for c in candidates) <= budget_limit, "Budget_Constraint"
    prob += pulp.lpSum(x[c['id']] * c['area'] for c in candidates) <= area_limit, "Area_Constraint"
    
    # 5. Solve using the default CBC solver packaged with PuLP
    try:
        # Resolve solver and run quietly
        status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
        status_name = pulp.LpStatus[status]
    except Exception as e:
        logger.error(f"PuLP solver execution failed: {e}")
        return {
            'status': 'Solver Error',
            'selections': [],
            'total_cost': 0.0,
            'total_area': 0.0,
            'total_cooling': 0.0
        }
        
    # 6. Extract selected candidates and compute summaries
    selections = []
    total_cost = 0.0
    total_area = 0.0
    total_cooling = 0.0
    
    for c in candidates:
        c_id = c['id']
        val = x[c_id].varValue
        if val is not None and val > 0.5:  # Binary choice selected
            selections.append(c)
            total_cost += c['cost']
            total_area += c['area']
            total_cooling += c['cooling_impact']
            
    logger.info(f"Optimization completed. Status: {status_name}. Selected: {len(selections)}/{len(candidates)} zones. Cooling achieved: {total_cooling:.3f}°C.")
    
    return {
        'status': status_name,
        'selections': selections,
        'total_cost': total_cost,
        'total_area': total_area,
        'total_cooling': total_cooling
    }
