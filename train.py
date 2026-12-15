"""
Pipeline de entrenamiento y evaluación para clasificación de nodos.

El modelo recibe el grafo completo (features y aristas de todos los nodos), pero la pérdida solo se 
calcula con las etiquetas de los nodos de entrenamiento y la accuracy se calcula sobre los nodos de 
validación y test.

"""

import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from models.gcn import GCN


# Datos

# Descargamos el dataset Cora y lo guardamos en la carpeta data
# Cora: 2708 artículos científicos (nodos), enlaces de citas (aristas),
# 1433 features binarias (bolsa de palabras) y 7 clases (temas).
dataset = Planetoid(root='data', name='Cora')
data = dataset[0]  # el dataset contiene un único grafo


# Modelo y optimizador

model = GCN(
    in_dim=dataset.num_features,    
    hidden_dim=64,
    out_dim=dataset.num_classes,    
)

# Adam con weight decay (regularización L2 sobre los pesos)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)


def train():
    """Realiza una época de entrenamiento y devuelve la pérdida."""
    model.train()                  # activa el dropout
    optimizer.zero_grad()          # reinicia los gradientes de la época anterior

    # Forward sobre el grafo completo: predicción para todos los nodos
    out = model(data.x, data.edge_index)

    # Entropía cruzada calculada solo sobre los nodos de entrenamiento
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])

    loss.backward()                # retropropagación
    optimizer.step()               # actualización de los pesos
    return loss.item()


@torch.no_grad()                   # no se calculan gradientes al evaluar
def evaluate(mask):
    """Devuelve la accuracy sobre los nodos indicados por mask (train, val o test)."""
    model.eval()                   # desactiva el dropout
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)       # clase con mayor puntuación
    correct = (pred[mask] == data.y[mask])
    return correct.float().mean().item()



# Bucle de entrenamiento

for epoch in range(1, 201):
    loss = train()

    # Cada 20 épocas mostramos la evolución en validación y test
    if epoch % 20 == 0:
        val_acc = evaluate(data.val_mask)
        test_acc = evaluate(data.test_mask)
        print(f'Época {epoch:3d} | loss {loss:.4f} | '
              f'val {val_acc:.4f} | test {test_acc:.4f}')