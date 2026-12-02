import numpy as np
import torch

# 1. Créer un tenseur
a = torch.tensor([[1., 2.], [3., 4.]])
print("a =\n", a)
print("forme :", a.shape, "| type :", a.dtype, "| appareil :", a.device)

# 2. Passer de NumPy à PyTorch, et inversement
n = np.arange(6).reshape(2, 3)
t = torch.from_numpy(n)
print("\nDepuis NumPy :\n", t)
print("Retour vers NumPy :\n", t.numpy())

# 3. Tenseurs tout faits
print("\nzéros :\n", torch.zeros(2, 3))
print("aléatoire (entre 0 et 1) :\n", torch.rand(2, 3))

# 4. Opérations
print("\na + 10 :\n", a + 10)
print("a * a (élément par élément) :\n", a * a)
print("a @ a (produit matriciel) :\n", a @ a)
print("moyenne :", a.mean().item())

# 5. Envoyer sur le GPU
g = a.to("cuda")
print("\nappareil :", g.device)
print("g @ g calculé sur le GPU :\n", g @ g)