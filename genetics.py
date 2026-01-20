# Imports
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.factors.discrete import State
from pgmpy.sampling import BayesianModelSampling
from pgmpy.models import DiscreteBayesianNetwork


# ---------Create nodes and conditional probabilityh distribution ------

def get_probs_gene_ancestor(varName):
    """
    Builds a conditional probability distribution (TabularCPD)
    using a priori probabilities, for a variable gene with no
    parents

    Parameter
    ----------
    varName : name of the variable (String)
    """
    probs_no_parent = TabularCPD(
        variable=varName,
        variable_card=3, 
        values=[
            [0.96],  
            [0.03],  
            [0.01]   
        ],
        state_names={varName: [0, 1, 2]}
    )
    return probs_no_parent
    


def get_probs_trait(varName,evidenceName):
    """
    Builds a conditional probability distribution (TabularCPD)
    for traits given the number of genes

    Parameters
    ----------
    varName : name of the traits variable (String)
    evidenceName: name of the evidence gene variable (String)
    """

    probs_with_parent = TabularCPD(
        variable=varName,
        variable_card=2,
        # columns = G = 0, 1, 2
        values=[
            [0.01, 0.56, 0.65],  # T vaut oui
            [0.99, 0.44, 0.35]   # T vaut non
        ],
        evidence=[evidenceName],
        evidence_card=[3],
        state_names={
            varName: ["oui", "non"],
            evidenceName: [0, 1, 2]
        }
    )
    return probs_with_parent

# constant defining mutation probability of a gene
prob_mutation = 0.01

def get_probs_heredity1(geneParent):
    """
    Computes probability of inheriting 1 gene from
    a given parent: 
    P(Gene_{inherited chromosome}|Gene_{parent})

    Parameter
    ----------
    geneParent: number of genes (0, 1 or 2) of the
    parent (father or mother)
    """
    # probabilité que le gène transmis soit muté avant mutation
    if geneParent == 0:
        p0 = 0.0          # le parent est sain
    elif geneParent == 1:
        p0 = 0.5          # une chance sur deux 
    elif geneParent == 2:
        p0 = 1.0          # toujours muté s'il en possede deux
    else:
        raise ValueError("geneParent must be 0, 1, or 2")

    m = prob_mutation

    # probabilité après  la mutation
    p_mutated = p0 * (1 - m) + (1 - p0) * m

    return p_mutated


def get_probs_gene(varNameChild,evidenceNameFather,evidenceNameMother):
    """
    Builds a conditional probability distribution (TabularCPD)
    for the number of genes of a child given the number of genes
    of each of the parents

    Parameters
    ----------
    varNameChild : name of the traits variable (String)
    evidenceName: name of the evidence gene variable (String)
    """

    # Les états possibles des gènes sont 0 1 2 
    gene_vals = [0, 1, 2]

    # On prépare 3 lignes pour les childs et 9 colonnes pour toutes les combinaisons parents
    probs_child0 = []  
    probs_child1 = [] 
    probs_child2 = [] 

    for gF in gene_vals:       
        for gM in gene_vals:    
            # probabilité de transmettre un gène muté
            pF = get_probs_heredity1(gF)
            pM = get_probs_heredity1(gM)

            # enfant
            p2 = pF * pM                       # 2 gènes mutés
            p0 = (1 - pF) * (1 - pM)           # 0 gène muté
            p1 = 1 - p0 - p2                   # le reste egale a  1 seul gène muté

            probs_child0.append(p0)
            probs_child1.append(p1)
            probs_child2.append(p2)

    cpd_child = TabularCPD(
        variable=varNameChild,
        variable_card=3,
        values=[
            probs_child0,   
            probs_child1,  
            probs_child2    
        ],
        evidence=[evidenceNameFather, evidenceNameMother],
        evidence_card=[3, 3],
        state_names={
            varNameChild: [0, 1, 2],
            evidenceNameFather: [0, 1, 2],
            evidenceNameMother: [0, 1, 2]
        }
    )

    return cpd_child


#  +----------------+-----+-----+-----+-----+-----+-----+-----+-----+-----+
#  | Gene_Father    |  2  |  2  |  2  |  1  |  1  |  0  |  0  |  0  |  0  |
#  +----------------+-----+-----+-----+-----+-----+-----+-----+-----+-----+
#  | Gene_Mother    |  2  |  1  |  0  |  2  |  1  |  0  |  2  |  1  |  0  |
#  +----------------+-----+-----+-----+-----+-----+-----+-----+-----+-----+
#  | Gene_Child=2   |                       ???                           |
#  +----------------+-----+-----+-----+-----+-----+-----+-----+-----+-----+
#  | Gene_Child=1   |                       ???                           |
#  +----------------+-----+-----+-----+-----+-----+-----+-----+-----+-----+
#  | Gene_Child=0   |                       ???                           |
#  +----------------+-----+-----+-----+-----+-----+-----+-----+-----+-----+


#--------------------Create a Bayesian Network for family n°1 --------------------------------

#--------------------Create a Bayesian Network for family n°1 --------------------------------

# on definis la structure
model1 = DiscreteBayesianNetwork([
    ('G_Leto', 'G_Paul'),
    ('G_Jessica', 'G_Paul'),
    ('G_Leto', 'G_Alia'),
    ('G_Jessica', 'G_Alia'),
    ('G_Leto', 'T_Leto'),
    ('G_Jessica', 'T_Jessica'),
    ('G_Paul', 'T_Paul'),
    ('G_Alia', 'T_Alia'),
])

# Distribution de probabilité des gènes pour les parents sans ascendants connus
cpd_G_Leto    = get_probs_gene_ancestor("G_Leto")
cpd_G_Jessica = get_probs_gene_ancestor("G_Jessica")

# CPDs pour Paul et Alia en fonction des gènes de Leto et Jessica

cpd_G_Paul = get_probs_gene("G_Paul", "G_Leto", "G_Jessica")
cpd_G_Alia = get_probs_gene("G_Alia", "G_Leto", "G_Jessica")

# Probabilités des traits en fonction des gènes

cpd_T_Leto    = get_probs_trait("T_Leto", "G_Leto")
cpd_T_Jessica = get_probs_trait("T_Jessica", "G_Jessica")
cpd_T_Paul    = get_probs_trait("T_Paul", "G_Paul")
cpd_T_Alia    = get_probs_trait("T_Alia", "G_Alia")

# On ajoute toutes les CPDs au réseau

model1.add_cpds(
    cpd_G_Leto, cpd_G_Jessica, cpd_G_Paul, cpd_G_Alia,
    cpd_T_Leto, cpd_T_Jessica, cpd_T_Paul, cpd_T_Alia
)


model1.check_model()

# viz = model1.to_graphviz()
# viz.draw('family1.png', prog='dot')


#--------------------Inference for family n°1 --------------------------------

# Exact inference 
infer = VariableElimination(model1)

#--------------------Inference for family n°1 --------------------------------

# Exact inference 
infer1 = VariableElimination(model1)


#  prédire G_paul en utilisant uniquement les observations des traits





evidence_traits = {
    'T_Leto': 'non',
    'T_Jessica': 'oui',
    'T_Paul': 'non',
    'T_Alia': 'oui'
}

dist_G_Paul_1 = infer1.query(variables=["G_Paul"], evidence=evidence_traits)
print("Distribution de G_Paul (avec seulement les traits) :")
print(dist_G_Paul_1)


# 2) prédire G_paul en connaissant aussi G_jessica=1 et G_Alia= 2
evidence_more = {
    'T_Leto': 'non',
    'T_Jessica': 'oui',
    'T_Paul': 'non',
    'T_Alia': 'oui',
    'G_Jessica': 1,
    'G_Alia': 2
}

dist_G_Paul_2 = infer1.query(variables=["G_Paul"], evidence=evidence_more)
print("Distribution de G_Paul (avec traits + G_Jessica=1 + G_Alia=2) :")
print(dist_G_Paul_2)



# Inférence approximative pour la famille 1 'échantillonnage'

sampler1 = BayesianModelSampling(model1)

from pgmpy.factors.discrete import State

# On utilise le rejection sampling pour approximer P(G_Paul | evidence_more)
 
evidence_states = [
    State('T_Leto', 'non'),
    State('T_Jessica', 'oui'),
    State('T_Paul', 'non'),
    State('T_Alia', 'oui'),
    State('G_Jessica', 1),
    State('G_Alia', 2),
]

samples = sampler1.rejection_sample(evidence=evidence_states, size=5000)
counts = samples['G_Paul'].value_counts()
print("Approx P(G_Paul | evidence_more) based on sampling :")
print(counts / counts.sum())

# Calculate predictions based on the evidence provided by the Trait variables


# Calculate predictions based on the evidence provided by the Trait variables and knowing that Jessica and Alia have resp. 1 and 2 genes



# Approximate inference


#--------------------Create a Bayesian Network for family n°2 --------------------------------

lstP = ['Charles', 'Diana', 'Michael', 'Carole', 'Harry', 'Meghan', 'William', 'Katherine', 'Philippa',
        'Archie', 'Liliet', 'George', 'Charlotte', 'Louis']

#--------------------Create a Bayesian Network for family n°2 --------------------------------

model2 = DiscreteBayesianNetwork([
    # Gene inheritance
    ('G_Charles', 'G_William'),
    ('G_Diana',   'G_William'),
    ('G_Charles', 'G_Harry'),
    ('G_Diana',   'G_Harry'),

    ('G_Michael', 'G_Katherine'),
    ('G_Carole',  'G_Katherine'),
    ('G_Michael', 'G_Philippa'),
    ('G_Carole',  'G_Philippa'),

    ('G_William',   'G_George'),
    ('G_Katherine', 'G_George'),
    ('G_William',   'G_Charlotte'),
    ('G_Katherine', 'G_Charlotte'),
    ('G_William',   'G_Louis'),
    ('G_Katherine', 'G_Louis'),

    ('G_Harry',  'G_Archie'),
    ('G_Meghan', 'G_Archie'),
    ('G_Harry',  'G_Liliet'),
    ('G_Meghan', 'G_Liliet'),

  # Relation entre le gène et le trait pour chaque personne

    *[(f'G_{p}', f'T_{p}') for p in lstP]
])

# Ancêtres = parents inconnus

ancestors = ['Charles', 'Diana', 'Michael', 'Carole', 'Meghan']

cpds_genes = []
cpds_traits = []

# 1) Gènes des ancêtres

for p in ancestors:
    cpds_genes.append(get_probs_gene_ancestor(f"G_{p}"))

# 2) Genes pour children avec parents
# (father, mother, child)
relations = [
    ('Charles', 'Diana', 'William'),
    ('Charles', 'Diana', 'Harry'),
    ('Michael', 'Carole', 'Katherine'),
    ('Michael', 'Carole', 'Philippa'),
    ('William', 'Katherine', 'George'),
    ('William', 'Katherine', 'Charlotte'),
    ('William', 'Katherine', 'Louis'),
    ('Harry', 'Meghan', 'Archie'),
    ('Harry', 'Meghan', 'Liliet'),
]

for father, mother, child in relations:
    cpds_genes.append(
        get_probs_gene(f"G_{child}", f"G_{father}", f"G_{mother}")
    )

# 3) Traits pour tous
for p in lstP:
    cpds_traits.append(get_probs_trait(f"T_{p}", f"G_{p}"))

# Ajouter tous les CPDs
model2.add_cpds(*(cpds_genes + cpds_traits))
model2.check_model()


# viz = model2.to_graphviz()
# viz.draw('family2.png', prog='dot')

#--------------------Inference for family n°2 --------------------------------

# Exact inference 
infer2 = VariableElimination(model2)
dicT = {'T_Charles': 'oui', 'T_Diana': 'non', 'T_Michael': 'non', 'T_Carole': 'non',
        'T_Harry': 'non', 'T_Meghan': 'non', 'T_William': 'non', 'T_Katherine': 'non', 'T_Philippa': 'oui',
        'T_Archie': 'oui', 'T_Liliet': 'non', 'T_George': 'non', 'T_Charlotte': 'non', 'T_Louis': 'oui'}


# 1) Prédire G pour George et Liliet à partir des traits observés

dist_G_George = infer2.query(variables=["G_George"], evidence=dicT)
dist_G_Liliet = infer2.query(variables=["G_Liliet"], evidence=dicT)

print("Distribution de G_George (avec seulement les traits) :")
print(dist_G_George)
print("Distribution de G_Liliet (avec seulement les traits) :")
print(dist_G_Liliet)

# 2) Même chose, en sachant que Katherine n’a aucune copie mutée

dicT_plus = dict(dicT)
dicT_plus['G_Katherine'] = 0

dist_G_George_2 = infer2.query(variables=["G_George"], evidence=dicT_plus)
dist_G_Liliet_2 = infer2.query(variables=["G_Liliet"], evidence=dicT_plus)

print("Distribution de G_George (avec traits + G_Katherine=0) :")
print(dist_G_George_2)
print("Distribution de G_Liliet (avec traits + G_Katherine=0) :")
print(dist_G_Liliet_2)
# Calculate predictions based on the evidence provided by the Trait variables

# Calculate predictions based on the evidence provided by the Trait variables and knowing that Meghan has no gene
