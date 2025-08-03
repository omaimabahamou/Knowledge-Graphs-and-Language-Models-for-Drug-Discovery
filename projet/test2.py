import requests
import pandas as pd

def get_pubchem_data(cids):
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{}/property/MolecularWeight,XLogP,TPSA/JSON"
    data = []

    for cid in cids:
        response = requests.get(url.format(cid))
        print(f"CID: {cid} - Status Code: {response.status_code}")  # Vérifie le statut de la requête
        print("Response JSON:", response.text)  # Affiche le JSON brut pour voir s'il est vide
        
        if response.status_code == 200:
            try:
                properties = response.json().get('PropertyTable', {}).get('Properties', [])
                if properties:
                    prop = properties[0]
                    data.append({
                        'CID': cid,
                        'MolecularWeight': prop.get('MolecularWeight', None),
                        'XLogP': prop.get('XLogP', None),
                        'TPSA': prop.get('TPSA', None)
                    })
            except Exception as e:
                print(f"Erreur JSON pour CID {cid}: {e}")
    
    return pd.DataFrame(data)

# Liste de CIDs (tu peux les changer)
cids = [2244, 5280, 3136, 5957, 60823]
df = get_pubchem_data(cids)

print(df)
