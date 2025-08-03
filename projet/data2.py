import json
from neo4j import GraphDatabase

# Connexion à Neo4j
uri = "bolt://localhost:7687"
username = "neo4j"
password = "12022003"
driver = GraphDatabase.driver(uri, auth=(username, password))

# Charger le fichier JSON
with open('PubChem_Desc.json', 'r') as file:
    chemicals_data = json.load(file)

# Fonction pour insérer les données dans Neo4j
def insert_compound_data(tx, compound):
    """ Insérer un composé chimique dans Neo4j. """
    name, smiles, descriptions = compound

    # Création du nœud pour le composé chimique
    query = """
    MERGE (c:Compound {smiles: $smiles})
    SET c.name = $name
    """
    tx.run(query, smiles=smiles, name=name)

    # Ajouter des descriptions (biologiques, rôles, métabolisme)
    for description in descriptions:
        tx.run("""
        MERGE (d:Description {text: $description})
        MERGE (c:Compound {smiles: $smiles})
        MERGE (c)-[:HAS_DESCRIPTION]->(d)
        """, smiles=smiles, description=description)

# Insérer les données dans Neo4j
with driver.session() as session:
    for compound in chemicals_data:
        session.write_transaction(insert_compound_data, compound)

print("Données insérées avec succès.")
