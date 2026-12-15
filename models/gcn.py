"""
Graph Convolutional Network (GCN)

Como hemos visto en la teoría, cada capa aplica la regla de propagación:

    H^(l+1) = σ( D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l) )

donde Ã = A + I es la matriz de adyacencia con self-loops y D̃ su matriz de grados. 

Cada capa es un filtro de grafo paso-bajo de orden 1, donde cada nodo promedia sus features 
con las de sus vecinos. Por eso funciona bien en grafos homofílicos, ya que los vecinos suelen ser 
de la misma clase, y suele empeorar en grafos heterofílicos.

"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5):
        """
        Parámetros
        in_dim     : número de features de entrada por nodo
        hidden_dim : tamaño de las capas ocultas
        out_dim    : número de clases
        num_layers : número de capas GCN (profundidad)
        dropout    : probabilidad de dropout antes de cada capa
        """
        super().__init__()
        self.dropout = dropout

        # Dimensiones de entrada y salida de cada capa
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]

        # ModuleList para que PyTorch registre los parámetros de todas las capas
        self.convs = torch.nn.ModuleList()
        for i in range(num_layers):
            # GCNConv implementa D̃^(-1/2) Ã D̃^(-1/2) X W
            self.convs.append(GCNConv(dims[i], dims[i + 1]))

    def forward(self, x, edge_index):
        """
        x          : features de los nodos, tamaño [N, in_dim]
        edge_index : aristas del grafo en formato [2, num_aristas]
                     (fila 0 = nodo origen, fila 1 = nodo destino)
        Devuelve los logits (puntuación de cada clase) de cada nodo: [N, out_dim]
        """
        for i, conv in enumerate(self.convs):
            # Dropout como regularización (solo activo en modo entrenamiento)
            x = F.dropout(x, p=self.dropout, training=self.training)
            # Agregación sobre el grafo + transformación lineal
            x = conv(x, edge_index)
            # No linealidad en todas las capas excepto la última:
            # La última capa no lleva ReLU porque devuelve una puntuación por clase (logits), no una probabilidad.
            if i < len(self.convs) - 1:
                x = F.relu(x)
        return x