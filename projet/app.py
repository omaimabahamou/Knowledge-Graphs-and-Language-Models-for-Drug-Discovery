from typing import Optional

from networkx import k_components # type: ignore
import streamlit as st # type: ignore
from rdkit import Chem # type: ignore
from rdkit.Chem import Descriptors, Draw, AllChem, Crippen, Fragments # type: ignore
from neo4j import GraphDatabase
from transformers import pipeline # type: ignore
import numpy as np # type: ignore
import pandas as pd
import json
import joblib 
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import py3Dmol # type: ignore
from Bio import Entrez # type: ignore

# --- Configuration de l'interface ---
st.set_page_config(page_title="🧪 Découverte de Médicaments", layout="wide")
st.title("🧪 Plateforme de Découverte de Médicaments")

# --- Glossaire amélioré ---
GLOSSARY = {
    "Poids moléculaire": "Masse totale de la molécule en Dalton (Da).",
    "logP": "Coefficient de partage indiquant la lipophilicité de la molécule.",
    "TPSA": "Surface polaire totale, liée à la perméabilité membranaire.",
    "Énergie de liaison": "Mesure de la stabilité d'une molécule après optimisation énergétique.",
    "HBA": "Nombre d'accepteurs de liaisons hydrogène",
    "HBD": "Nombre de donneurs de liaisons hydrogène",
    "QED": "Druglikeness quantitative (0-1)",
    "Règle de 5": "Critères de Lipinski pour l'absorption orale des médicaments"
}

st.sidebar.header("📖 Glossaire des termes")
for term, description in GLOSSARY.items():
    with st.sidebar.expander(term):
        st.write(description)

uri = "bolt://localhost:7687"
username = "neo4j"
password = "12022003"
driver = GraphDatabase.driver(uri, auth=(username, password))

def check_neo4j_connection():
    try:
        with driver.session() as session:
            session.run("RETURN 1")
        return True
    except Exception as e:
        st.error(f"⚠️ Erreur de connexion à Neo4j: {e}")
        return False

if not check_neo4j_connection():
    st.stop()
        
        

def get_molecule_info(smiles):
    with driver.session() as session:
        result = session.run("""
            MATCH (m:Compound {smiles: $smiles})-[:HAS_DESCRIPTION]->(d:Description)
            RETURN m.smiles AS smiles, m.molecular_weight AS molecular_weight, collect(d.text) AS descriptions
        """, smiles=smiles)
        
        return result.single() if result.peek() else None
    


class BioBERTAnalyzer:
    def __init__(self):
        self.model = pipeline("feature-extraction", model="dmis-lab/biobert-v1.1")
        
class BioBERTAnalyzer:
    def __init__(self):
        self.model = pipeline("feature-extraction", model="dmis-lab/biobert-v1.1")

    def analyze_molecule(self, smiles):
        return self.model(smiles)[0]  # Retourne l'embedding du SMILES

    def get_related_literature(self, smiles):
        Entrez.email = "user@example.com"
        try:
            handle = Entrez.esearch(db="pubmed", term=smiles, retmax=5)
            results = Entrez.read(handle)
            ids = results["IdList"]
            return ids
        except Exception as e:
            st.warning(f"Erreur PubMed: {e}")
            return []

biobert_analyzer = BioBERTAnalyzer()

def calculate_advanced_properties(molecule):
    """Calcule des propriétés moléculaires avancées."""
    if not molecule:
        return None

    props = {
        "Poids moléculaire": Descriptors.ExactMolWt(molecule),
        "logP": Crippen.MolLogP(molecule),
        "TPSA": Descriptors.TPSA(molecule),
        "HBA": Descriptors.NumHAcceptors(molecule),
        "HBD": Descriptors.NumHDonors(molecule),
        "RotBonds": Descriptors.NumRotatableBonds(molecule),
        "Rings": Descriptors.RingCount(molecule),
        "AromaticRings": Descriptors.NumAromaticRings(molecule),
        "QED": Descriptors.qed(molecule),
        "Nombre d'atomes": molecule.GetNumAtoms(),
        "Nombre de cycles": molecule.GetRingInfo().NumRings(),
        "FCSP3": Descriptors.FractionCSP3(molecule),
        "Nombre de liaisons rotatives": Descriptors.NumRotatableBonds(molecule)
    }
    
    # Règle de 5 de Lipinski
    props["Lipinski_Violations"] = 0
    if props["Poids moléculaire"] > 500: props["Lipinski_Violations"] += 1
    if props["logP"] > 5: props["Lipinski_Violations"] += 1
    if props["HBA"] > 10: props["Lipinski_Violations"] += 1
    if props["HBD"] > 5: props["Lipinski_Violations"] += 1
    
    return props

def plot_molecular_properties(properties):
    """
    Visualize molecular properties using various plots
    """
    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(12, 6))
    
    # Bar plot for main molecular properties
    key_properties = ['Poids moléculaire', 'logP', 'TPSA', 'QED']
    values = [properties[key] for key in key_properties]
    
    plt.subplot(121)
    sns.barplot(x=key_properties, y=values)
    plt.xticks(rotation=45)
    plt.title('Propriétés Moléculaires Principales')
    
    # Radar plot for drug-likeness properties
    plt.subplot(122)
    categories = ['HBA', 'HBD', 'RotBonds', 'Rings']
    values = [properties[cat] for cat in categories]
    
    # Add the first value again to close the polygon
    categories = categories + [categories[0]]
    values = values + [values[0]]
    
    # Calculate angle for each axis
    angles = [n / float(len(categories)-1) * 2 * np.pi for n in range(len(categories))]
    
    # Draw the plot
    ax = plt.subplot(122, polar=True)
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.3)
    
    # Set the labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories[:-1])
    plt.title('Profil Drug-likeness')
    
    # Adjust layout and display
    plt.tight_layout()
    st.pyplot(fig)

toxic_model = joblib.load('toxic_model.pkl')    

def analyze_toxicity(molecule, properties):
    """Analyse améliorée de la toxicité."""
    # Charges les modèles de toxicité
    models = {
        'toxicity': toxic_model, # type: ignore
        'liver_tox': joblib.load('models/liver_toxicity_model.pkl'),
        'cardio_tox': joblib.load('models/cardio_toxicity_model.pkl')
    }
    
    features = np.array([
        properties["Poids moléculaire"],
        properties["logP"],
        properties["TPSA"],
        properties["HBA"],
        properties["HBD"],
        properties["RotBonds"]
    ]).reshape(1, -1)
    
    results = {
        'general_toxicity': models['toxicity'].predict_proba(features)[0][1],
        'liver_toxicity': models['liver_tox'].predict_proba(features)[0][1],
        'cardio_toxicity': models['cardio_tox'].predict_proba(features)[0][1]
    }
    
    return results

def create_3d_viewer(molecule) -> Optional[str]:
    """
    Creates a 3D viewer for the molecule and returns HTML string
    """
    try:
        # Add hydrogens and generate 3D conformation
        mol = Chem.AddHs(molecule)
        AllChem.EmbedMolecule(mol, randomSeed=42, maxAttempts=1000)
        
        # Optimize geometry
        AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
        
        # Create MOL block
        mol_block = Chem.MolToMolBlock(mol)
        
        # Create HTML content with embedded 3Dmol.js viewer
        html_content = f"""
        <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.1/3Dmol-min.js"></script>
        <div id="viewer" style="height: 400px; width: 600px; position: relative;"></div>
        <script>
            let viewer = $3Dmol.createViewer("viewer", {{
                backgroundColor: "white"
            }});
            viewer.addModel(`{mol_block}`, "mol");
            viewer.setStyle({{}}, {{
                stick: {{radius: 0.2}},
                sphere: {{scale: 0.3}}
            }});
            viewer.addSurface($3Dmol.VDW, {{
                opacity: 0.7,
                color: "spectrum"
            }});
            viewer.zoomTo();
            viewer.render();
        </script>
        """
        return html_content
        
    except Exception as e:
        st.error(f"Erreur lors de la génération de la vue 3D: {e}")
        return None
        
    except Exception as e:
        st.error(f"Erreur lors de la génération de la vue 3D: {e}")
        return None
    
def analyze_molecule_similarity(smiles_input, reference_molecules=None):
    """
    Analyse la similarité entre la molécule d'entrée et un ensemble de références
    """
    if reference_molecules is None:
        # Molécules de référence avec leurs propriétés connues
        reference_molecules = {
            'Aspirine': 'CC(=O)OC1=CC=CC=C1C(=O)O',
            'Paracétamol': 'CC(=O)NC1=CC=C(O)C=C1',
            'Ibuprofène': 'CC(C)CC1=CC=C(C(C)C(=O)O)C=C1',
            'Morphine': 'CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C=C4)O',
            'Metformine': 'CN(C)C(=N)NC(=N)N'
        }
    
    embeddings = {}
    labels = []
    all_embeddings = []
    
    # Get input molecule embedding and flatten it
    try:
        input_embedding = biobert_analyzer.analyze_molecule(smiles_input)
        input_embedding_flat = np.mean(input_embedding, axis=0)  # Average across sequence length
        embeddings['Input'] = input_embedding_flat
        labels.append('Molécule analysée')
        all_embeddings.append(input_embedding_flat)
        
        # Process reference molecules
        for name, smiles in reference_molecules.items():
            try:
                embedding = biobert_analyzer.analyze_molecule(smiles)
                embedding_flat = np.mean(embedding, axis=0)  # Average across sequence length
                embeddings[name] = embedding_flat
                labels.append(name)
                all_embeddings.append(embedding_flat)
            except Exception as e:
                st.warning(f"Erreur lors de l'analyse de {name}: {e}")
                continue
        
        # Stack all embeddings into a single numpy array
        all_embeddings_array = np.stack(all_embeddings)
        return all_embeddings_array, labels, embeddings
        
    except Exception as e:
        st.error(f"Erreur lors de l'analyse de similarité: {e}")
        return np.array([]), [], {}

def plot_enhanced_projections(embeddings, labels, title_prefix=""):
    """
    Crée des visualisations améliorées pour PCA et t-SNE
    """
    # Réduire la dimensionnalité
    pca = PCA(n_components=2)
    tsne = TSNE(n_components=2, perplexity=3, random_state=42)
    
    pca_result = pca.fit_transform(embeddings)
    tsne_result = tsne.fit_transform(embeddings)
    
    # Palette de couleurs distincte
    colors = sns.color_palette("husl", len(labels))
    
    # Créer les visualisations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # PCA plot
    scatter1 = ax1.scatter(pca_result[:, 0], pca_result[:, 1], c=colors)
    ax1.set_title(f"{title_prefix}Projection PCA")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    
    # t-SNE plot
    scatter2 = ax2.scatter(tsne_result[:, 0], tsne_result[:, 1], c=colors)
    ax2.set_title(f"{title_prefix}Projection t-SNE")
    ax2.set_xlabel("Dimension 1")
    ax2.set_ylabel("Dimension 2")
    
    # Ajouter les labels
    for i, label in enumerate(labels):
        ax1.annotate(label, (pca_result[i, 0], pca_result[i, 1]), 
                    xytext=(5, 5), textcoords='offset points')
        ax2.annotate(label, (tsne_result[i, 0], tsne_result[i, 1]), 
                    xytext=(5, 5), textcoords='offset points')
    
    plt.tight_layout()
    return fig, pca_result, tsne_result    


# --- Interface utilisateur améliorée ---
def main():
    with st.sidebar:
        st.header("📥 Entrée des données")
        smiles_input = st.text_input("Entrez un composé (SMILES) :")
        analysis_type = st.selectbox(
            "Type d'analyse",
            ["Basique", "Avancée", "Toxicité", "Literature"]
        )

    if smiles_input:
        molecule = Chem.MolFromSmiles(smiles_input)
        if not molecule:
            st.error("❌ SMILES invalide.")
            return

        # Analyse de base
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🖼️ Structure 2D")
            img = Draw.MolToImage(molecule, size=(400, 400))
            st.image(img, caption="Structure moléculaire")
        with col2:
           st.subheader("🔮 Vue 3D interactive")
           viewer_html = create_3d_viewer(molecule)
           if viewer_html:
              st.components.v1.html(viewer_html, height=700 , width=700)  # Fixed: Using correct Streamlit components path
              st.caption("Utilisez la souris pour faire pivoter la molécule")
           else:
             st.warning("Impossible de générer la visualisation 3D.")
        
           
           
        
  

        # Informations Neo4j
        molecule_info = get_molecule_info(smiles_input)
        if molecule_info:
            st.success(f"✅ Molécule trouvée dans Neo4j: {molecule_info['smiles']}")
            if molecule_info.get("descriptions"):
                st.write("📝 Descriptions associées :")
                for desc in molecule_info["descriptions"]:
                    st.info(f"- {desc}")
        else:
            st.warning("❌ Molécule inconnue dans la base de données.")

        # Propriétés et analyses
        properties = calculate_advanced_properties(molecule)
        if properties:
            st.subheader("📊 Propriétés moléculaires")
            
            # Affichage des propriétés en colonnes
            cols = st.columns(3)
            for i, (prop, value) in enumerate(properties.items()):
                cols[i % 3].metric(prop, f"{value:.2f}" if isinstance(value, float) else value)

            # Visualisation des propriétés
            plot_molecular_properties(properties)

        # Analyse de toxicité
        toxicity_results = analyze_toxicity(molecule, properties)
        st.subheader("⚠️ Analyse de toxicité")
        
        cols = st.columns(3)
        cols[0].metric("Toxicité générale", f"{toxicity_results['general_toxicity']:.1%}")
        cols[1].metric("Hépatotoxicité", f"{toxicity_results['liver_toxicity']:.1%}")
        cols[2].metric("Cardiotoxicité", f"{toxicity_results['cardio_toxicity']:.1%}")

        st.subheader("Règle de 5 de Lipinski")
        lipinski_data = {
        'Critère': ['Poids moléculaire < 500', 'logP < 5', 'HBA < 10', 'HBD < 5'],
        'Valeur': [
            properties['Poids moléculaire'],
            properties['logP'],
            properties['HBA'],
            properties['HBD']
        ],
        'Limite': [500, 5, 10, 5],
        'Conforme': [
            properties['Poids moléculaire'] <= 500,
            properties['logP'] <= 5,
            properties['HBA'] <= 10,
            properties['HBD'] <= 5
        ]
       }
    
        df_lipinski = pd.DataFrame(lipinski_data)
    
    # Create a styled table
        def color_compliance(val):
         return 'background-color: lightgreen' if val else 'background-color: lightcoral'
    
        styled_df = df_lipinski.style.apply(lambda x: [''] * len(x) if x.name != 'Conforme' 
                                      else [color_compliance(v) for v in x], axis=1)
    
        st.dataframe(styled_df)

        if smiles_input:
          molecule = Chem.MolFromSmiles(smiles_input)
          if not molecule:
            st.error("❌ SMILES invalide.")
        else:
          st.success("✅ Molécule valide analysée par BioBERT.")
        
        # Analyse de similarité
        all_embeddings, labels, embeddings_dict = analyze_molecule_similarity(smiles_input)
        
        # Créer et afficher les visualisations améliorées
        st.subheader("📊 Analyse de similarité moléculaire")
        fig, pca_coords, tsne_coords = plot_enhanced_projections(
            all_embeddings, 
            labels,
            "Similarité moléculaire - "
        )
        st.pyplot(fig)
        
     
        
   
        
        # Recherche d'articles liés
        articles = biobert_analyzer.get_related_literature(smiles_input)
        st.subheader("📚 Articles PubMed Associés")
        if articles:
            for article_id in articles:
                st.write(f"🔹 [Article {article_id}](https://pubmed.ncbi.nlm.nih.gov/{article_id}/)")
        else:
            st.info("Aucun article trouvé.")
     
       

        # Export des résultats
        with st.sidebar:
            st.header("📤 Export")
            export_format = st.selectbox("Format d'export", ["CSV", "JSON"])
            if st.button("Exporter"):
                data = {
                    "SMILES": smiles_input,
                    "Propriétés": properties,
                    "Toxicité": toxicity_results,
                    "Neo4j_Info": molecule_info
                }
                
                if export_format == "CSV":
                    df = pd.DataFrame([data])
                    st.download_button(
                        "Télécharger CSV",
                        df.to_csv(index=False).encode('utf-8'),
                        "resultats.csv",
                        "text/csv"
                    )
                else:
                    st.download_button(
                        "Télécharger JSON",
                        json.dumps(data),
                        "resultats.json",
                        "application/json"
                    )

if __name__ == "__main__":
    main()