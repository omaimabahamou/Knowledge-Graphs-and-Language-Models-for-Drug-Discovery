from neo4j import GraphDatabase
import json

# Connexion à Neo4j
uri = "bolt://localhost:7687"
username = "neo4j"
password = "12022003"
driver = GraphDatabase.driver(uri, auth=(username, password))

# Charger les données JSON
with open("ChEMBL_QA.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Fonction pour insérer les données dans Neo4j
def insert_data(tx, compound_id, qa_pairs):
    tx.run("MERGE (c:Compound {id: $compound_id})", compound_id=compound_id)
    for question, answer in qa_pairs:
        tx.run("""
            MATCH (c:Compound {id: $compound_id})
            MERGE (q:QuestionAnswer {question: $question, answer: $answer})
            MERGE (c)-[:HAS_QUESTION]->(q)
        """, compound_id=compound_id, question=question, answer=answer)

# Exécuter l'importation
with driver.session() as session:
    for compound_id, qa_pairs in data.items():
        session.write_transaction(insert_data, compound_id, qa_pairs)

print("Données importées avec succès dans Neo4j !")

# Fermer la connexion
driver.close()
