"""
Evolutionary Strategy: Genetic Algorithm for Drug Molecule Discovery
Single-file Flask application
Run: pip install flask && python drug_ga.py
"""

import random
import math
import json
import copy
import threading
import time
from flask import Flask, jsonify, request, render_template_string

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────────
# MOLECULAR BUILDING BLOCKS
# ─────────────────────────────────────────────────────────────────

ATOMS = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'P']
ATOM_WEIGHTS = {'C': 12, 'N': 14, 'O': 16, 'S': 32, 'F': 19, 'Cl': 35.5, 'Br': 80, 'P': 31, 'H': 1}
ATOM_VALENCE  = {'C': 4,  'N': 3,  'O': 2,  'S': 2,  'F': 1,  'Cl': 1,   'Br': 1,  'P': 5}
BOND_TYPES    = [1, 2, 3]  # single, double, triple

FUNCTIONAL_GROUPS = {
    'hydroxyl':    [('O', 1), ('H', 1)],
    'amine':       [('N', 1), ('H', 2)],
    'carboxyl':    [('C', 1), ('O', 2), ('O', 1), ('H', 1)],
    'amide':       [('C', 1), ('N', 1), ('O', 2)],
    'ester':       [('C', 1), ('O', 1), ('O', 2)],
    'ketone':      [('C', 1), ('O', 2)],
    'aldehyde':    [('C', 1), ('O', 2), ('H', 1)],
    'nitrile':     [('C', 1), ('N', 3)],
    'sulfonyl':    [('S', 1), ('O', 2), ('O', 2)],
    'phosphate':   [('P', 1), ('O', 2)],
    'halide_F':    [('F', 1)],
    'halide_Cl':   [('Cl', 1)],
    'aromatic':    [('C', 1), ('C', 1), ('C', 1), ('C', 1), ('C', 1), ('C', 1)],
}

DRUG_SCAFFOLDS = [
    # (name, atom_list, bond_matrix_flat, ring_count, aromatic)
    ('benzene',     ['C','C','C','C','C','C'],               6, True),
    ('pyridine',    ['C','C','C','C','C','N'],               6, True),
    ('pyrimidine',  ['C','C','N','C','N','C'],               6, True),
    ('imidazole',   ['C','C','N','C','N'],                   5, True),
    ('thiophene',   ['C','C','C','C','S'],                   5, True),
    ('furan',       ['C','C','C','C','O'],                   5, True),
    ('indole',      ['C','C','C','C','C','C','C','N','C'],   9, True),
    ('quinoline',   ['C','C','C','C','C','C','C','C','N','C'],10, True),
    ('morpholine',  ['C','C','O','C','C','N'],               6, False),
    ('piperazine',  ['C','C','N','C','C','N'],               6, False),
    ('cyclohexane', ['C','C','C','C','C','C'],               6, False),
    ('cyclopentane',['C','C','C','C','C'],                   5, False),
]

# ─────────────────────────────────────────────────────────────────
# MOLECULE REPRESENTATION
# ─────────────────────────────────────────────────────────────────

class Molecule:
    """Graph-based molecule representation for GA"""

    def __init__(self):
        self.atoms   = []     # list of atom symbols
        self.bonds   = []     # list of (i, j, bond_order)
        self.scaffold = None  # scaffold name
        self.groups  = []     # attached functional groups

    @classmethod
    def from_scaffold(cls, scaffold_name=None):
        mol = cls()
        if scaffold_name is None:
            sc = random.choice(DRUG_SCAFFOLDS)
        else:
            sc = next((s for s in DRUG_SCAFFOLDS if s[0] == scaffold_name), random.choice(DRUG_SCAFFOLDS))
        mol.scaffold = sc[0]
        mol.atoms    = list(sc[1])
        n = len(mol.atoms)
        # ring bonds
        for i in range(n):
            bond_ord = 2 if (sc[3] and i % 2 == 0) else 1
            mol.bonds.append((i, (i+1) % n, bond_ord))
        # Add 1-4 random functional groups
        n_groups = random.randint(1, 4)
        for _ in range(n_groups):
            mol._attach_random_group()
        return mol

    def _attach_random_group(self):
        gname, gatoms = random.choice(list(FUNCTIONAL_GROUPS.items()))
        attach_idx = random.randint(0, len(self.atoms)-1)
        start = len(self.atoms)
        for sym, bord in gatoms:
            self.atoms.append(sym)
            self.bonds.append((attach_idx, len(self.atoms)-1, bord))
            attach_idx = len(self.atoms)-1
        self.groups.append(gname)

    def copy(self):
        m = Molecule()
        m.atoms    = self.atoms[:]
        m.bonds    = self.bonds[:]
        m.scaffold = self.scaffold
        m.groups   = self.groups[:]
        return m

    # ── Molecular Property Calculators ──────────────────────────

    def molecular_weight(self):
        mw = sum(ATOM_WEIGHTS.get(a, 12) for a in self.atoms)
        # Estimate implicit H
        for a in self.atoms:
            valence = ATOM_VALENCE.get(a, 0)
            used = sum(b for i,j,b in self.bonds if self.atoms[i]==a or self.atoms[j]==a)
            implicit_h = max(0, valence - used)
            mw += implicit_h * 1
        return round(mw, 2)

    def logp_estimate(self):
        """Crippen-style LogP estimation"""
        contrib = {'C': 0.20, 'N': -0.74, 'O': -0.67, 'S': 0.11,
                   'F': 0.14, 'Cl': 0.60, 'Br': 0.84, 'P': -0.18}
        lp = sum(contrib.get(a, 0) for a in self.atoms)
        # Ring contribution
        n_rings = self._ring_count()
        lp += n_rings * 0.35
        return round(lp, 2)

    def hbd(self):
        """H-Bond Donors: N-H and O-H"""
        donors = 0
        donor_atoms = [i for i,a in enumerate(self.atoms) if a in ('N','O')]
        for idx in donor_atoms:
            bonded = [b for i,j,b in self.bonds if i==idx or j==idx]
            if sum(bonded) < ATOM_VALENCE.get(self.atoms[idx], 2):
                donors += 1
        return donors

    def hba(self):
        """H-Bond Acceptors: N and O atoms"""
        return sum(1 for a in self.atoms if a in ('N','O'))

    def tpsa(self):
        """Topological Polar Surface Area estimate"""
        psa = 0
        for a in self.atoms:
            if a == 'O': psa += 9.23
            elif a == 'N': psa += 12.36
            elif a == 'S': psa += 7.91
            elif a == 'P': psa += 13.59
        return round(psa, 2)

    def rotatable_bonds(self):
        """Count single bonds not in rings"""
        return sum(1 for i,j,b in self.bonds if b == 1 and i != (j+1)%len(self.atoms))

    def _ring_count(self):
        n = len(self.atoms)
        e = len(self.bonds)
        # Euler formula: rings = edges - nodes + 1 (for connected graph)
        return max(0, e - n + 1)

    def to_dict(self):
        return {
            'atoms':    self.atoms,
            'bonds':    self.bonds,
            'scaffold': self.scaffold,
            'groups':   list(set(self.groups)),
            'mw':       self.molecular_weight(),
            'logp':     self.logp_estimate(),
            'hbd':      self.hbd(),
            'hba':      self.hba(),
            'tpsa':     self.tpsa(),
            'rot_bonds': self.rotatable_bonds(),
        }

    def to_smiles_like(self):
        """Generate a pseudo-SMILES string"""
        if not self.atoms:
            return ''
        visited = set()
        result  = []
        def dfs(node):
            visited.add(node)
            result.append(self.atoms[node])
            for i,j,b in self.bonds:
                nxt = j if i==node else (i if j==node else None)
                if nxt is not None and nxt not in visited:
                    bond_sym = '' if b==1 else ('=' if b==2 else '#')
                    result.append(bond_sym)
                    dfs(nxt)
        dfs(0)
        return ''.join(result)


# ─────────────────────────────────────────────────────────────────
# FITNESS FUNCTION — Lipinski + Target Binding Score
# ─────────────────────────────────────────────────────────────────

TARGET_PROFILE = {
    # Ideal target (simulated kinase inhibitor profile)
    'mw_ideal':   420,
    'logp_ideal':  3.0,
    'hbd_ideal':   2,
    'hba_ideal':   5,
    'tpsa_ideal': 75,
}

def fitness(mol):
    """
    Multi-objective fitness combining:
    1. Lipinski Rule of Five compliance
    2. Drug-likeness (QED approximation)
    3. Synthetic accessibility estimate
    4. Target binding score (simulated)
    """
    mw   = mol.molecular_weight()
    logp = mol.logp_estimate()
    hbd  = mol.hbd()
    hba  = mol.hba()
    tpsa = mol.tpsa()
    rot  = mol.rotatable_bonds()
    n    = len(mol.atoms)

    score = 0.0

    # ── Rule of Five (0-50 pts) ──────────────────────────────────
    ro5_violations = 0
    if mw   > 500: ro5_violations += 1
    if logp > 5:   ro5_violations += 1
    if hbd  > 5:   ro5_violations += 1
    if hba  > 10:  ro5_violations += 1
    score += (4 - ro5_violations) * 12.5

    # ── Ideal property proximity (0-30 pts) ──────────────────────
    mw_score   = max(0, 10 - abs(mw   - TARGET_PROFILE['mw_ideal'])   / 20)
    logp_score = max(0, 5  - abs(logp - TARGET_PROFILE['logp_ideal']))
    hbd_score  = max(0, 5  - abs(hbd  - TARGET_PROFILE['hbd_ideal'])  * 2)
    hba_score  = max(0, 5  - abs(hba  - TARGET_PROFILE['hba_ideal'])  * 1.5)
    tpsa_score = max(0, 5  - abs(tpsa - TARGET_PROFILE['tpsa_ideal']) / 10)
    score += mw_score + logp_score + hbd_score + hba_score + tpsa_score

    # ── Synthetic accessibility (0-10 pts) ───────────────────────
    sa = 10 - min(10, rot * 0.5 + max(0, n - 30) * 0.3)
    score += sa

    # ── Ring diversity bonus (0-10 pts) ──────────────────────────
    ring_score = min(10, mol._ring_count() * 3)
    score += ring_score

    # ── Simulated target binding (0-20 pts) ──────────────────────
    # Based on pharmacophore matching heuristics
    groups = mol.groups
    binding = 0
    if 'hydroxyl'  in groups: binding += 3
    if 'amine'     in groups: binding += 4
    if 'carboxyl'  in groups: binding += 3
    if 'aromatic'  in groups: binding += 5
    if 'halide_F'  in groups: binding += 2
    if 'halide_Cl' in groups: binding += 2
    # Penalise too many halogens
    halogen_count = sum(1 for a in mol.atoms if a in ('F','Cl','Br'))
    binding -= max(0, halogen_count - 3) * 2
    score += min(20, max(0, binding))

    return round(min(100, max(0, score)), 3)


# ─────────────────────────────────────────────────────────────────
# GENETIC ALGORITHM OPERATORS
# ─────────────────────────────────────────────────────────────────

def tournament_selection(population, scores, k=3):
    """Tournament selection"""
    indices  = random.sample(range(len(population)), k)
    best_idx = max(indices, key=lambda i: scores[i])
    return population[best_idx].copy()

def crossover(p1, p2):
    """Single-point crossover at atom level"""
    if len(p1.atoms) < 2 or len(p2.atoms) < 2:
        return p1.copy(), p2.copy()

    pt1 = random.randint(1, len(p1.atoms)-1)
    pt2 = random.randint(1, len(p2.atoms)-1)

    c1 = Molecule()
    c2 = Molecule()

    c1.atoms    = p1.atoms[:pt1] + p2.atoms[pt2:]
    c2.atoms    = p2.atoms[:pt2] + p1.atoms[pt1:]
    c1.scaffold = p1.scaffold
    c2.scaffold = p2.scaffold

    # Rebuild bonds for c1
    c1.bonds = []
    n1 = len(c1.atoms)
    for i,j,b in p1.bonds:
        if i < pt1 and j < pt1:
            c1.bonds.append((i,j,b))
    offset = pt1 - pt2
    for i,j,b in p2.bonds:
        if i >= pt2 and j >= pt2:
            ni, nj = i + offset, j + offset
            if 0 <= ni < n1 and 0 <= nj < n1:
                c1.bonds.append((ni, nj, b))
    if pt1 < n1:
        c1.bonds.append((pt1-1, pt1, 1))

    # Rebuild bonds for c2
    c2.bonds = []
    n2 = len(c2.atoms)
    for i,j,b in p2.bonds:
        if i < pt2 and j < pt2:
            c2.bonds.append((i,j,b))
    offset2 = pt2 - pt1
    for i,j,b in p1.bonds:
        if i >= pt1 and j >= pt1:
            ni, nj = i + offset2, j + offset2
            if 0 <= ni < n2 and 0 <= nj < n2:
                c2.bonds.append((ni, nj, b))
    if pt2 < n2:
        c2.bonds.append((pt2-1, pt2, 1))

    c1.groups = list(set(p1.groups[:len(p1.groups)//2] + p2.groups[len(p2.groups)//2:]))
    c2.groups = list(set(p2.groups[:len(p2.groups)//2] + p1.groups[len(p1.groups)//2:]))

    return c1, c2

def mutate(mol, mutation_rate=0.3):
    """Apply random mutations"""
    m = mol.copy()

    if random.random() < mutation_rate:
        mut_type = random.choice(['add_atom', 'remove_atom', 'change_atom',
                                  'add_bond', 'change_bond', 'add_group',
                                  'remove_group', 'swap_scaffold'])

        if mut_type == 'add_atom' and len(m.atoms) < 50:
            new_atom = random.choice(ATOMS)
            attach   = random.randint(0, len(m.atoms)-1)
            m.atoms.append(new_atom)
            m.bonds.append((attach, len(m.atoms)-1, random.choice([1,2])))

        elif mut_type == 'remove_atom' and len(m.atoms) > 5:
            idx = random.randint(0, len(m.atoms)-1)
            m.atoms.pop(idx)
            m.bonds = [(i if i<idx else i-1, j if j<idx else j-1, b)
                       for i,j,b in m.bonds if i != idx and j != idx]

        elif mut_type == 'change_atom' and m.atoms:
            idx = random.randint(0, len(m.atoms)-1)
            m.atoms[idx] = random.choice(ATOMS)

        elif mut_type == 'add_bond' and len(m.atoms) > 1:
            i = random.randint(0, len(m.atoms)-1)
            j = random.randint(0, len(m.atoms)-1)
            if i != j:
                m.bonds.append((i, j, random.choice([1,2])))

        elif mut_type == 'change_bond' and m.bonds:
            idx = random.randint(0, len(m.bonds)-1)
            i,j,_ = m.bonds[idx]
            m.bonds[idx] = (i, j, random.choice([1,2]))

        elif mut_type == 'add_group':
            m._attach_random_group()

        elif mut_type == 'remove_group' and m.groups:
            m.groups.pop(random.randint(0, len(m.groups)-1))

        elif mut_type == 'swap_scaffold':
            new_sc  = random.choice(DRUG_SCAFFOLDS)
            m.scaffold = new_sc[0]

    return m

def elitism(population, scores, n_elite=2):
    """Keep top n_elite molecules unchanged"""
    sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [population[i].copy() for i in sorted_idx[:n_elite]]


# ─────────────────────────────────────────────────────────────────
# GENETIC ALGORITHM ENGINE
# ─────────────────────────────────────────────────────────────────

class GAEngine:
    def __init__(self):
        self.reset()

    def reset(self):
        self.running       = False
        self.generation    = 0
        self.population    = []
        self.scores        = []
        self.history       = []       # per-generation stats
        self.best_mol      = None
        self.best_score    = 0.0
        self.all_best      = []       # top candidates over all time
        self.config        = {
            'pop_size':       30,
            'n_generations':  50,
            'mutation_rate':  0.35,
            'crossover_rate': 0.70,
            'tournament_k':   3,
            'elitism':        2,
        }
        self._lock = threading.Lock()

    def initialize_population(self):
        self.population = []
        for _ in range(self.config['pop_size']):
            scaffold = random.choice(DRUG_SCAFFOLDS)[0]
            self.population.append(Molecule.from_scaffold(scaffold))
        self.scores = [fitness(m) for m in self.population]
        self._update_best()

    def _update_best(self):
        for i, (mol, sc) in enumerate(zip(self.population, self.scores)):
            if sc > self.best_score:
                self.best_score = sc
                self.best_mol   = mol.copy()
            # Maintain hall of fame (top 10 unique)
            if sc > 70:
                self.all_best.append({'mol': mol.to_dict(), 'score': sc, 'gen': self.generation})
                # Keep top 10
                self.all_best.sort(key=lambda x: x['score'], reverse=True)
                self.all_best = self.all_best[:10]

    def step(self):
        """Execute one generation"""
        cfg = self.config
        new_pop = []

        # Elitism
        new_pop.extend(elitism(self.population, self.scores, cfg['elitism']))

        # Fill rest of population
        while len(new_pop) < cfg['pop_size']:
            p1 = tournament_selection(self.population, self.scores, cfg['tournament_k'])
            if random.random() < cfg['crossover_rate']:
                p2  = tournament_selection(self.population, self.scores, cfg['tournament_k'])
                c1, c2 = crossover(p1, p2)
            else:
                c1, c2 = p1.copy(), p1.copy()

            c1 = mutate(c1, cfg['mutation_rate'])
            c2 = mutate(c2, cfg['mutation_rate'])
            new_pop.extend([c1, c2])

        self.population = new_pop[:cfg['pop_size']]
        self.scores     = [fitness(m) for m in self.population]
        self.generation += 1
        self._update_best()

        # Record stats
        avg   = sum(self.scores) / len(self.scores)
        best  = max(self.scores)
        worst = min(self.scores)
        self.history.append({
            'generation': self.generation,
            'best':       round(best, 2),
            'avg':        round(avg, 2),
            'worst':      round(worst, 2),
            'diversity':  round(len(set(s.scaffold for s in self.population)) / len(self.population), 3),
        })

    def run_async(self, on_complete=None):
        def _run():
            self.running = True
            self.initialize_population()
            for _ in range(self.config['n_generations']):
                if not self.running:
                    break
                with self._lock:
                    self.step()
                time.sleep(0.05)  # Allow UI polling
            self.running = False
            if on_complete:
                on_complete()
        t = threading.Thread(target=_run, daemon=True)
        t.start()

    def get_state(self):
        with self._lock:
            top_idx = sorted(range(len(self.scores)), key=lambda i: self.scores[i], reverse=True)[:5]
            return {
                'running':    self.running,
                'generation': self.generation,
                'best_score': round(self.best_score, 2),
                'history':    self.history[-60:],  # last 60 gens
                'top_mols':   [{'mol': self.population[i].to_dict(),
                                'score': round(self.scores[i], 2)} for i in top_idx],
                'best_mol':   self.best_mol.to_dict() if self.best_mol else None,
                'all_best':   [{'mol': x['mol'], 'score': x['score'], 'gen': x['gen']}
                               for x in self.all_best],
                'config':     self.config,
            }

ga = GAEngine()

# ─────────────────────────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/api/start', methods=['POST'])
def start():
    data = request.get_json(silent=True) or {}
    ga.reset()
    for key in ['pop_size','n_generations','mutation_rate','crossover_rate','tournament_k','elitism']:
        if key in data:
            val = data[key]
            if key in ['pop_size','n_generations','tournament_k','elitism']:
                val = int(val)
            else:
                val = float(val)
            ga.config[key] = val
    ga.run_async()
    return jsonify({'status': 'started', 'config': ga.config})

@app.route('/api/stop', methods=['POST'])
def stop():
    ga.running = False
    return jsonify({'status': 'stopped'})

@app.route('/api/reset', methods=['POST'])
def reset():
    ga.reset()
    return jsonify({'status': 'reset'})

@app.route('/api/state')
def state():
    return jsonify(ga.get_state())

@app.route('/api/step', methods=['POST'])
def step():
    if not ga.population:
        ga.initialize_population()
    else:
        ga.step()
    return jsonify(ga.get_state())


# ─────────────────────────────────────────────────────────────────
# HTML / JS / CSS — SINGLE FILE UI
# ─────────────────────────────────────────────────────────────────

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>MolEvolver — Genetic Drug Discovery</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap" rel="stylesheet"/>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
:root{
  --bg:#060a0f;
  --panel:#0c1118;
  --panel2:#111820;
  --border:#1e2d3d;
  --accent:#00e5ff;
  --accent2:#7c3aed;
  --accent3:#10b981;
  --warn:#f59e0b;
  --danger:#ef4444;
  --text:#e2e8f0;
  --muted:#4a6080;
  --radius:10px;
  --glow: 0 0 20px rgba(0,229,255,.18);
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:'Space Mono',monospace;min-height:100vh;overflow-x:hidden}

/* ── HEADER ── */
header{
  display:flex;align-items:center;justify-content:space-between;
  padding:18px 32px;
  background:linear-gradient(90deg,rgba(0,229,255,.06),transparent);
  border-bottom:1px solid var(--border);
  position:sticky;top:0;z-index:100;backdrop-filter:blur(12px);
}
.logo{font-family:'Syne',sans-serif;font-weight:800;font-size:1.5rem;
  background:linear-gradient(90deg,var(--accent),var(--accent2));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
  letter-spacing:-.02em}
.logo span{font-weight:400;opacity:.6;font-size:.85rem;margin-left:8px;
  -webkit-text-fill-color:var(--muted);font-family:'Space Mono',monospace}
.status-pill{
  display:flex;align-items:center;gap:8px;
  padding:6px 14px;border-radius:20px;
  background:var(--panel2);border:1px solid var(--border);font-size:.75rem;
}
.status-dot{width:8px;height:8px;border-radius:50%;background:var(--muted);transition:.3s}
.status-dot.running{background:var(--accent3);box-shadow:0 0 8px var(--accent3);animation:pulse 1.2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
.gen-counter{font-family:'Syne',sans-serif;font-weight:600;font-size:1rem;color:var(--accent)}

/* ── LAYOUT ── */
.app{display:grid;grid-template-columns:280px 1fr;grid-template-rows:auto 1fr;gap:0;min-height:calc(100vh - 64px)}
.sidebar{
  grid-row:1/3;
  border-right:1px solid var(--border);
  background:var(--panel);
  padding:20px;
  display:flex;flex-direction:column;gap:16px;
  overflow-y:auto;
}
.main-content{padding:20px 24px;display:flex;flex-direction:column;gap:18px;overflow-y:auto}

/* ── PANELS ── */
.panel{
  background:var(--panel2);border:1px solid var(--border);
  border-radius:var(--radius);padding:16px;
}
.panel-title{
  font-family:'Syne',sans-serif;font-weight:600;font-size:.78rem;
  text-transform:uppercase;letter-spacing:.08em;
  color:var(--muted);margin-bottom:14px;
  display:flex;align-items:center;gap:6px;
}
.panel-title::before{content:'';display:inline-block;width:3px;height:12px;
  background:var(--accent);border-radius:2px}

/* ── CONTROLS ── */
.field{margin-bottom:12px}
.field label{display:block;font-size:.72rem;color:var(--muted);margin-bottom:5px;text-transform:uppercase;letter-spacing:.06em}
.field input[type=range]{width:100%;accent-color:var(--accent);cursor:pointer}
.field-val{display:flex;justify-content:space-between;align-items:center}
.field-val input[type=number]{
  width:64px;padding:4px 8px;
  background:var(--panel);border:1px solid var(--border);
  border-radius:5px;color:var(--text);font-family:'Space Mono',monospace;font-size:.8rem;
}
.field-val input[type=number]:focus{outline:none;border-color:var(--accent)}

/* ── BUTTONS ── */
.btn{
  display:inline-flex;align-items:center;justify-content:center;gap:7px;
  padding:10px 18px;border-radius:8px;font-family:'Space Mono',monospace;
  font-size:.78rem;font-weight:700;cursor:pointer;transition:.2s;border:none;
  text-transform:uppercase;letter-spacing:.06em;width:100%;
}
.btn-primary{background:linear-gradient(135deg,var(--accent),#00a8c4);color:#000;box-shadow:var(--glow)}
.btn-primary:hover{transform:translateY(-1px);filter:brightness(1.1)}
.btn-secondary{background:transparent;border:1px solid var(--border);color:var(--text)}
.btn-secondary:hover{border-color:var(--accent);color:var(--accent)}
.btn-danger{background:rgba(239,68,68,.15);border:1px solid rgba(239,68,68,.3);color:var(--danger)}
.btn-danger:hover{background:rgba(239,68,68,.25)}
.btn-group{display:flex;flex-direction:column;gap:8px}
.btn:disabled{opacity:.4;cursor:not-allowed;transform:none!important;filter:none!important}

/* ── METRICS GRID ── */
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.metric{
  background:var(--panel2);border:1px solid var(--border);
  border-radius:var(--radius);padding:14px 16px;
  position:relative;overflow:hidden;
}
.metric::after{
  content:'';position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,var(--accent),var(--accent2));
}
.metric-label{font-size:.68rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px}
.metric-value{font-family:'Syne',sans-serif;font-weight:800;font-size:1.7rem;color:var(--accent)}
.metric-sub{font-size:.68rem;color:var(--muted);margin-top:3px}

/* ── CHART ── */
.chart-wrap{height:220px;position:relative}

/* ── MOLECULE CARDS ── */
.mol-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}
.mol-card{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);
  padding:14px;cursor:pointer;transition:.2s;
  position:relative;overflow:hidden;
}
.mol-card:hover{border-color:var(--accent);transform:translateY(-2px);box-shadow:var(--glow)}
.mol-card.selected{border-color:var(--accent);background:rgba(0,229,255,.05)}
.mol-score{
  font-family:'Syne',sans-serif;font-weight:800;font-size:1.3rem;
  margin-bottom:6px;
}
.mol-scaffold{font-size:.7rem;color:var(--muted);margin-bottom:8px;text-transform:capitalize}
.mol-smiles{font-size:.65rem;color:var(--accent2);word-break:break-all;
  background:rgba(124,58,237,.08);padding:4px 6px;border-radius:4px;margin-bottom:8px;
  max-height:40px;overflow:hidden}
.mol-props{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.prop{font-size:.65rem;background:rgba(255,255,255,.03);border-radius:4px;
  padding:3px 6px;display:flex;justify-content:space-between}
.prop-name{color:var(--muted)}
.prop-val{color:var(--text);font-weight:700}

/* ── DETAIL PANE ── */
.detail-wrap{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.mol-canvas-wrap{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);
  display:flex;align-items:center;justify-content:center;min-height:200px;
  position:relative;overflow:hidden;
}
.mol-canvas-wrap canvas{display:block}
.props-detail{background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);padding:16px}
.props-detail h3{font-family:'Syne',sans-serif;font-weight:600;font-size:.85rem;color:var(--accent);margin-bottom:12px}
.ro5-row{display:flex;align-items:center;gap:10px;margin-bottom:8px;font-size:.78rem}
.ro5-pass{color:var(--accent3)}
.ro5-fail{color:var(--danger)}
.ro5-bar{flex:1;height:6px;background:var(--border);border-radius:3px;overflow:hidden}
.ro5-bar-fill{height:100%;border-radius:3px;transition:.5s}

/* ── HALL OF FAME ── */
.hof-list{display:flex;flex-direction:column;gap:6px}
.hof-item{
  display:flex;align-items:center;gap:10px;
  padding:8px 10px;border-radius:6px;background:var(--panel);
  border:1px solid var(--border);font-size:.72rem;cursor:pointer;transition:.15s;
}
.hof-item:hover{border-color:var(--accent3)}
.hof-rank{width:22px;height:22px;border-radius:50%;background:var(--panel2);
  display:flex;align-items:center;justify-content:center;font-weight:700;font-size:.65rem;
  flex-shrink:0}
.hof-rank.gold{background:rgba(245,158,11,.2);color:var(--warn);border:1px solid rgba(245,158,11,.4)}
.hof-rank.silver{background:rgba(148,163,184,.15);color:#94a3b8;border:1px solid rgba(148,163,184,.3)}
.hof-rank.bronze{background:rgba(180,120,80,.15);color:#b47850;border:1px solid rgba(180,120,80,.3)}
.hof-score{margin-left:auto;font-weight:700;color:var(--accent3)}

/* ── TABS ── */
.tabs{display:flex;gap:2px;border-bottom:1px solid var(--border);margin-bottom:16px}
.tab{padding:8px 16px;font-size:.75rem;cursor:pointer;border-bottom:2px solid transparent;
  text-transform:uppercase;letter-spacing:.06em;color:var(--muted);transition:.2s}
.tab.active{color:var(--accent);border-bottom-color:var(--accent)}
.tab-content{display:none}
.tab-content.active{display:block}

/* ── PROGRESS BAR ── */
.progress-wrap{height:6px;background:var(--border);border-radius:3px;overflow:hidden;margin-top:6px}
.progress-bar{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));
  border-radius:3px;transition:.3s;width:0%}

/* ── SVG MOLECULE VIZ ── */
.mol-svg{width:100%;height:200px}

/* ── TOOLTIP ── */
.tooltip{position:fixed;background:var(--panel2);border:1px solid var(--border);
  border-radius:6px;padding:8px 12px;font-size:.72rem;pointer-events:none;
  z-index:999;opacity:0;transition:.15s;max-width:220px}

/* ── LOG ── */
.log{height:120px;overflow-y:auto;font-size:.68rem;color:var(--muted);
  background:var(--panel);border:1px solid var(--border);border-radius:6px;padding:8px;
  font-family:'Space Mono',monospace}
.log-entry{margin-bottom:2px}
.log-entry.good{color:var(--accent3)}
.log-entry.warn{color:var(--warn)}
.log-entry.info{color:var(--accent)}

/* ── RESPONSIVE ── */
@media(max-width:900px){
  .app{grid-template-columns:1fr}
  .sidebar{grid-row:auto;border-right:none;border-bottom:1px solid var(--border)}
  .metrics{grid-template-columns:repeat(2,1fr)}
  .detail-wrap{grid-template-columns:1fr}
}
</style>
</head>
<body>

<header>
  <div class="logo">MolEvolver <span>// Genetic Drug Discovery Engine</span></div>
  <div style="display:flex;align-items:center;gap:16px">
    <div class="status-pill">
      <div class="status-dot" id="statusDot"></div>
      <span id="statusText">IDLE</span>
    </div>
    <div class="gen-counter">GEN <span id="genNum">0</span> / <span id="genTotal">50</span></div>
  </div>
</header>

<div class="app">

  <!-- ── SIDEBAR ── -->
  <aside class="sidebar">

    <div class="panel-title">GA Parameters</div>

    <div class="field">
      <label>Population Size</label>
      <div class="field-val">
        <input type="range" id="popSize" min="10" max="100" value="30"
          oninput="document.getElementById('popSizeVal').value=this.value">
        <input type="number" id="popSizeVal" value="30" min="10" max="100"
          oninput="document.getElementById('popSize').value=this.value">
      </div>
    </div>

    <div class="field">
      <label>Generations</label>
      <div class="field-val">
        <input type="range" id="nGens" min="10" max="200" value="50"
          oninput="document.getElementById('nGensVal').value=this.value;document.getElementById('genTotal').textContent=this.value">
        <input type="number" id="nGensVal" value="50" min="10" max="200"
          oninput="document.getElementById('nGens').value=this.value;document.getElementById('genTotal').textContent=this.value">
      </div>
    </div>

    <div class="field">
      <label>Mutation Rate</label>
      <div class="field-val">
        <input type="range" id="mutRate" min="0.05" max="0.80" step="0.05" value="0.35"
          oninput="document.getElementById('mutRateVal').value=this.value">
        <input type="number" id="mutRateVal" value="0.35" min="0.05" max="0.80" step="0.05"
          oninput="document.getElementById('mutRate').value=this.value">
      </div>
    </div>

    <div class="field">
      <label>Crossover Rate</label>
      <div class="field-val">
        <input type="range" id="crossRate" min="0.10" max="1.0" step="0.05" value="0.70"
          oninput="document.getElementById('crossRateVal').value=this.value">
        <input type="number" id="crossRateVal" value="0.70" min="0.10" max="1.0" step="0.05"
          oninput="document.getElementById('crossRate').value=this.value">
      </div>
    </div>

    <div class="field">
      <label>Tournament Size K</label>
      <div class="field-val">
        <input type="range" id="tournK" min="2" max="8" value="3"
          oninput="document.getElementById('tournKVal').value=this.value">
        <input type="number" id="tournKVal" value="3" min="2" max="8"
          oninput="document.getElementById('tournK').value=this.value">
      </div>
    </div>

    <div class="field">
      <label>Elitism Count</label>
      <div class="field-val">
        <input type="range" id="elitism" min="0" max="10" value="2"
          oninput="document.getElementById('elitismVal').value=this.value">
        <input type="number" id="elitismVal" value="2" min="0" max="10"
          oninput="document.getElementById('elitism').value=this.value">
      </div>
    </div>

    <div class="btn-group" style="margin-top:8px">
      <button class="btn btn-primary" id="btnStart" onclick="startGA()">▶ Run Evolution</button>
      <button class="btn btn-secondary" id="btnStep" onclick="stepGA()">⊕ Step</button>
      <button class="btn btn-danger"   id="btnStop" onclick="stopGA()" disabled>■ Stop</button>
      <button class="btn btn-secondary" onclick="resetGA()">↺ Reset</button>
    </div>

    <div class="progress-wrap"><div class="progress-bar" id="progressBar"></div></div>

    <div style="margin-top:8px">
      <div class="panel-title" style="margin-bottom:8px">Evolution Log</div>
      <div class="log" id="evLog"></div>
    </div>

  </aside>

  <!-- ── MAIN ── -->
  <main class="main-content">

    <!-- Metrics -->
    <div class="metrics">
      <div class="metric">
        <div class="metric-label">Best Score</div>
        <div class="metric-value" id="mBest">—</div>
        <div class="metric-sub">out of 100</div>
      </div>
      <div class="metric" style="--accent:var(--accent3)">
        <div class="metric-label">Avg Score</div>
        <div class="metric-value" id="mAvg" style="color:var(--accent3)">—</div>
        <div class="metric-sub">population avg</div>
      </div>
      <div class="metric" style="--accent:var(--accent2)">
        <div class="metric-label">Diversity</div>
        <div class="metric-value" id="mDiv" style="color:var(--accent2)">—</div>
        <div class="metric-sub">scaffold ratio</div>
      </div>
      <div class="metric" style="--accent:var(--warn)">
        <div class="metric-label">Generation</div>
        <div class="metric-value" id="mGen" style="color:var(--warn)">0</div>
        <div class="metric-sub">current cycle</div>
      </div>
    </div>

    <!-- Chart -->
    <div class="panel">
      <div class="panel-title">Fitness Evolution</div>
      <div class="chart-wrap"><canvas id="fitnessChart"></canvas></div>
    </div>

    <!-- Tabs -->
    <div class="panel">
      <div class="tabs">
        <div class="tab active" onclick="switchTab('top')">Top Candidates</div>
        <div class="tab" onclick="switchTab('hof')">Hall of Fame</div>
        <div class="tab" onclick="switchTab('detail')">Molecule Detail</div>
      </div>

      <div id="tabTop" class="tab-content active">
        <div class="mol-grid" id="molGrid"></div>
      </div>

      <div id="tabHof" class="tab-content">
        <div class="hof-list" id="hofList"></div>
      </div>

      <div id="tabDetail" class="tab-content">
        <div id="detailEmpty" style="color:var(--muted);font-size:.8rem;padding:20px 0">
          Click a molecule card to inspect it here.
        </div>
        <div id="detailPane" style="display:none">
          <div class="detail-wrap">
            <div class="mol-canvas-wrap">
              <canvas id="molCanvas" width="340" height="200"></canvas>
            </div>
            <div class="props-detail">
              <h3 id="detailTitle">Molecule Detail</h3>
              <div id="ro5Rows"></div>
            </div>
          </div>
          <div style="margin-top:12px;font-size:.72rem;color:var(--muted)">
            Pseudo-SMILES: <span id="detailSmiles" style="color:var(--accent2)"></span>
          </div>
        </div>
      </div>
    </div>

  </main>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
// ── Chart Setup ──────────────────────────────────────────────────
const ctx = document.getElementById('fitnessChart').getContext('2d');
const chart = new Chart(ctx, {
  type: 'line',
  data: {
    labels: [],
    datasets: [
      { label: 'Best',  data: [], borderColor: '#00e5ff', backgroundColor: 'rgba(0,229,255,.08)',
        tension: 0.4, pointRadius: 0, fill: true },
      { label: 'Avg',   data: [], borderColor: '#10b981', backgroundColor: 'rgba(16,185,129,.05)',
        tension: 0.4, pointRadius: 0, fill: false },
      { label: 'Worst', data: [], borderColor: '#4a6080', backgroundColor: 'transparent',
        tension: 0.4, pointRadius: 0, borderDash: [4,4], fill: false },
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    animation: { duration: 0 },
    plugins: { legend: { labels: { color: '#4a6080', font: { family: 'Space Mono', size: 10 } } } },
    scales: {
      x: { ticks: { color: '#4a6080', font: { size: 9 } }, grid: { color: '#1e2d3d' } },
      y: { min: 0, max: 100, ticks: { color: '#4a6080', font: { size: 9 } }, grid: { color: '#1e2d3d' } }
    }
  }
});

// ── State ────────────────────────────────────────────────────────
let pollInterval = null;
let selectedMol  = null;

// ── Controls ─────────────────────────────────────────────────────
function getConfig() {
  return {
    pop_size:       parseInt(document.getElementById('popSizeVal').value),
    n_generations:  parseInt(document.getElementById('nGensVal').value),
    mutation_rate:  parseFloat(document.getElementById('mutRateVal').value),
    crossover_rate: parseFloat(document.getElementById('crossRateVal').value),
    tournament_k:   parseInt(document.getElementById('tournKVal').value),
    elitism:        parseInt(document.getElementById('elitismVal').value),
  };
}

async function startGA() {
  await fetch('/api/start', { method:'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(getConfig()) });
  document.getElementById('btnStart').disabled = true;
  document.getElementById('btnStop').disabled  = false;
  document.getElementById('btnStep').disabled  = true;
  setStatus('running');
  log('Evolution started', 'info');
  startPolling();
}

async function stopGA() {
  await fetch('/api/stop', { method:'POST' });
  stopPolling();
  setStatus('stopped');
  document.getElementById('btnStart').disabled = false;
  document.getElementById('btnStop').disabled  = true;
  document.getElementById('btnStep').disabled  = false;
  log('Evolution stopped', 'warn');
}

async function resetGA() {
  stopPolling();
  await fetch('/api/reset', { method:'POST' });
  chart.data.labels = [];
  chart.data.datasets.forEach(d => d.data = []);
  chart.update();
  document.getElementById('molGrid').innerHTML = '';
  document.getElementById('hofList').innerHTML = '';
  document.getElementById('mBest').textContent = '—';
  document.getElementById('mAvg').textContent  = '—';
  document.getElementById('mDiv').textContent  = '—';
  document.getElementById('mGen').textContent  = '0';
  document.getElementById('genNum').textContent = '0';
  document.getElementById('progressBar').style.width = '0%';
  document.getElementById('btnStart').disabled = false;
  document.getElementById('btnStop').disabled  = true;
  document.getElementById('btnStep').disabled  = false;
  setStatus('idle');
  log('Reset complete', 'warn');
}

async function stepGA() {
  const r = await fetch('/api/step', { method:'POST' });
  const s = await r.json();
  updateUI(s);
}

// ── Polling ──────────────────────────────────────────────────────
function startPolling() {
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(async () => {
    const r = await fetch('/api/state');
    const s = await r.json();
    updateUI(s);
    if (!s.running) {
      stopPolling();
      document.getElementById('btnStart').disabled = false;
      document.getElementById('btnStop').disabled  = true;
      document.getElementById('btnStep').disabled  = false;
      setStatus('done');
      log(`Evolution complete — best score: ${s.best_score}`, 'good');
    }
  }, 300);
}
function stopPolling() { if (pollInterval) { clearInterval(pollInterval); pollInterval = null; } }

// ── UI Update ────────────────────────────────────────────────────
function updateUI(state) {
  const nGens = parseInt(document.getElementById('nGensVal').value);
  document.getElementById('genNum').textContent = state.generation;
  document.getElementById('mGen').textContent   = state.generation;
  document.getElementById('mBest').textContent  = state.best_score;
  document.getElementById('progressBar').style.width = (state.generation / nGens * 100) + '%';

  if (state.history.length) {
    const last = state.history[state.history.length - 1];
    document.getElementById('mAvg').textContent = last.avg;
    document.getElementById('mDiv').textContent = last.diversity;
    // Chart
    chart.data.labels = state.history.map(h => h.generation);
    chart.data.datasets[0].data = state.history.map(h => h.best);
    chart.data.datasets[1].data = state.history.map(h => h.avg);
    chart.data.datasets[2].data = state.history.map(h => h.worst);
    chart.update('none');
  }

  renderMolGrid(state.top_mols);
  renderHof(state.all_best);

  // Auto-log milestones
  if (state.generation > 0 && state.generation % 10 === 0)
    log(`Gen ${state.generation} — best: ${state.best_score}`, 'good');
}

// ── Molecule Grid ─────────────────────────────────────────────────
function scoreColor(s) {
  if (s >= 80) return '#10b981';
  if (s >= 60) return '#00e5ff';
  if (s >= 40) return '#f59e0b';
  return '#ef4444';
}

function renderMolGrid(mols) {
  const g = document.getElementById('molGrid');
  g.innerHTML = '';
  mols.forEach((item, idx) => {
    const m = item.mol;
    const s = item.score;
    const div = document.createElement('div');
    div.className = 'mol-card' + (selectedMol === idx ? ' selected' : '');
    div.onclick = () => { selectedMol = idx; showDetail(item); renderMolGrid(mols); };
    const groups = (m.groups||[]).slice(0,3).join(', ') || 'none';
    div.innerHTML = `
      <div class="mol-score" style="color:${scoreColor(s)}">${s} <span style="font-size:.65rem;color:var(--muted);font-weight:400">/ 100</span></div>
      <div class="mol-scaffold">${m.scaffold || 'unknown'} scaffold</div>
      <div class="mol-smiles">${pseudoSMILES(m)}</div>
      <div class="mol-props">
        <div class="prop"><span class="prop-name">MW</span><span class="prop-val">${m.mw}</span></div>
        <div class="prop"><span class="prop-name">LogP</span><span class="prop-val">${m.logp}</span></div>
        <div class="prop"><span class="prop-name">HBD</span><span class="prop-val">${m.hbd}</span></div>
        <div class="prop"><span class="prop-name">HBA</span><span class="prop-val">${m.hba}</span></div>
        <div class="prop"><span class="prop-name">TPSA</span><span class="prop-val">${m.tpsa}</span></div>
        <div class="prop"><span class="prop-name">RotB</span><span class="prop-val">${m.rot_bonds}</span></div>
      </div>
      <div style="margin-top:8px;font-size:.62rem;color:var(--muted)">Groups: ${groups}</div>`;
    g.appendChild(div);
  });
}

function pseudoSMILES(m) {
  // Build simple text representation
  const atoms = (m.atoms||[]).slice(0, 20);
  return atoms.join('-') + (m.atoms.length > 20 ? '...' : '');
}

// ── Hall of Fame ─────────────────────────────────────────────────
function renderHof(hof) {
  const list = document.getElementById('hofList');
  list.innerHTML = '';
  const rankClass = ['gold','silver','bronze'];
  hof.forEach((item, i) => {
    const m = item.mol;
    const div = document.createElement('div');
    div.className = 'hof-item';
    div.onclick = () => { showDetail({mol: m, score: item.score}); switchTab('detail'); };
    div.innerHTML = `
      <div class="hof-rank ${rankClass[i]||''}">${i+1}</div>
      <div>
        <div style="font-weight:700;font-size:.75rem">${m.scaffold||'?'}</div>
        <div style="color:var(--muted);font-size:.65rem">MW:${m.mw} LogP:${m.logp} Gen:${item.gen}</div>
      </div>
      <div class="hof-score">${item.score}</div>`;
    list.appendChild(div);
  });
  if (!hof.length) list.innerHTML = '<div style="color:var(--muted);font-size:.75rem;padding:8px">No candidates yet (score > 70 required)</div>';
}

// ── Detail View ──────────────────────────────────────────────────
function showDetail(item) {
  switchTab('detail');
  const m = item.mol;
  document.getElementById('detailEmpty').style.display = 'none';
  document.getElementById('detailPane').style.display  = 'block';
  document.getElementById('detailTitle').textContent = `${m.scaffold||'?'} — Score ${item.score}`;
  document.getElementById('detailSmiles').textContent = pseudoSMILES(m);

  // Ro5 bars
  const ro5 = document.getElementById('ro5Rows');
  const props = [
    {name:'MW',   val:m.mw,       ideal:500, unit:'',    pass: m.mw<=500},
    {name:'LogP', val:m.logp,     ideal:5,   unit:'',    pass: m.logp<=5},
    {name:'HBD',  val:m.hbd,      ideal:5,   unit:'',    pass: m.hbd<=5},
    {name:'HBA',  val:m.hba,      ideal:10,  unit:'',    pass: m.hba<=10},
    {name:'TPSA', val:m.tpsa,     ideal:140, unit:'Å²',  pass: m.tpsa<=140},
    {name:'RotB', val:m.rot_bonds,ideal:10,  unit:'',    pass: m.rot_bonds<=10},
  ];
  ro5.innerHTML = props.map(p => {
    const pct = Math.min(100, (p.val / p.ideal) * 100);
    const color = p.pass ? 'var(--accent3)' : 'var(--danger)';
    return `<div class="ro5-row">
      <span style="width:40px;flex-shrink:0;color:var(--muted)">${p.name}</span>
      <div class="ro5-bar"><div class="ro5-bar-fill" style="width:${pct}%;background:${color}"></div></div>
      <span class="${p.pass?'ro5-pass':'ro5-fail'}" style="width:60px;text-align:right;flex-shrink:0">${p.val}${p.unit}</span>
      <span style="font-size:.65rem;margin-left:4px">${p.pass?'✓':'✗'}</span>
    </div>`;
  }).join('');

  // Draw molecule
  drawMolecule(m);
}

// ── Canvas Molecule Renderer ──────────────────────────────────────
function drawMolecule(m) {
  const canvas = document.getElementById('molCanvas');
  const ctx2 = canvas.getContext('2d');
  ctx2.clearRect(0, 0, canvas.width, canvas.height);

  const atoms = m.atoms || [];
  const bonds = m.bonds || [];
  const n = atoms.length;
  if (!n) return;

  // Layout atoms in a circular + tree arrangement
  const W = canvas.width, H = canvas.height;
  const cx = W/2, cy = H/2;
  const R  = Math.min(W, H) * 0.3;
  const pos = [];

  if (n <= 8) {
    // Pure circle
    for (let i = 0; i < n; i++) {
      const a = (i / n) * 2 * Math.PI - Math.PI/2;
      pos.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
    }
  } else {
    // Inner ring + outer ring
    const n1 = Math.ceil(n / 2);
    const n2 = n - n1;
    for (let i = 0; i < n1; i++) {
      const a = (i / n1) * 2 * Math.PI - Math.PI/2;
      pos.push([cx + R * 0.55 * Math.cos(a), cy + R * 0.55 * Math.sin(a)]);
    }
    for (let i = 0; i < n2; i++) {
      const a = (i / n2) * 2 * Math.PI - Math.PI/2;
      pos.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
    }
  }

  // Draw bonds
  bonds.forEach(([i, j, bord]) => {
    if (!pos[i] || !pos[j]) return;
    const [x1, y1] = pos[i], [x2, y2] = pos[j];
    ctx2.beginPath();
    ctx2.strokeStyle = bord === 2 ? '#00a8c4' : bord === 3 ? '#7c3aed' : '#2d4a6a';
    ctx2.lineWidth   = bord === 2 ? 2.5 : bord === 3 ? 3 : 1.5;
    ctx2.moveTo(x1, y1); ctx2.lineTo(x2, y2);
    ctx2.stroke();
    // Double bond offset
    if (bord >= 2) {
      const dx = y2 - y1, dy = x1 - x2;
      const len = Math.sqrt(dx*dx+dy*dy) || 1;
      const ox = dx/len*3, oy = dy/len*3;
      ctx2.beginPath();
      ctx2.strokeStyle = bord===3?'#a78bfa':'#0097b2';
      ctx2.lineWidth = 1;
      ctx2.moveTo(x1+ox,y1+oy); ctx2.lineTo(x2+ox,y2+oy);
      ctx2.stroke();
    }
  });

  // Draw atoms
  const atomColors = {C:'#94a3b8',N:'#60a5fa',O:'#f87171',S:'#fbbf24',
                      F:'#34d399',Cl:'#4ade80',Br:'#fb923c',P:'#c084fc'};
  atoms.forEach((atom, i) => {
    if (!pos[i]) return;
    const [x, y] = pos[i];
    const r = atom === 'C' ? 7 : 9;
    ctx2.beginPath();
    ctx2.arc(x, y, r, 0, 2*Math.PI);
    ctx2.fillStyle = atomColors[atom] || '#94a3b8';
    ctx2.fill();
    ctx2.strokeStyle = '#000';
    ctx2.lineWidth = 1;
    ctx2.stroke();
    ctx2.fillStyle = '#fff';
    ctx2.font = `bold ${atom.length > 1 ? 7 : 9}px Space Mono`;
    ctx2.textAlign = 'center';
    ctx2.textBaseline = 'middle';
    ctx2.fillText(atom, x, y);
  });
}

// ── Tabs ─────────────────────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab').forEach((t,i) => {
    const names = ['top','hof','detail'];
    t.classList.toggle('active', names[i] === name);
  });
  document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
  document.getElementById('tab' + name.charAt(0).toUpperCase() + name.slice(1)).classList.add('active');
}

// ── Status ───────────────────────────────────────────────────────
function setStatus(s) {
  const dot  = document.getElementById('statusDot');
  const text = document.getElementById('statusText');
  dot.className  = 'status-dot' + (s === 'running' ? ' running' : '');
  text.textContent = s.toUpperCase();
}

// ── Log ──────────────────────────────────────────────────────────
function log(msg, type='info') {
  const el = document.getElementById('evLog');
  const d  = document.createElement('div');
  d.className = `log-entry ${type}`;
  const t = new Date().toLocaleTimeString('en',{hour12:false,hour:'2-digit',minute:'2-digit',second:'2-digit'});
  d.textContent = `[${t}] ${msg}`;
  el.appendChild(d);
  el.scrollTop = el.scrollHeight;
}

log('MolEvolver ready. Configure parameters and click Run Evolution.', 'info');
</script>
</body>
</html>
"""

if __name__ == '__main__':
    print("=" * 60)
    print("  MolEvolver — Genetic Drug Discovery Engine")
    print("  http://127.0.0.1:5050")
    print("=" * 60)
    app.run(debug=False, port=5050, threaded=True)