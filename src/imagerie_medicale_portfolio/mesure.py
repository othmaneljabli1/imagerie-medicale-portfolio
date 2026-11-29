"""Outils de mesure sur des images médicales DICOM (scanner)."""

import numpy as np
import pydicom
from scipy.ndimage import uniform_filter1d


def charger_ct(chemin):
    """Lit un fichier DICOM de scanner et renvoie (hu, dy, dx, ds).

    hu : image en unités Hounsfield ; dy, dx : taille d'un pixel en mm.
    """
    ds = pydicom.dcmread(chemin)
    pente = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    hu = ds.pixel_array.astype(np.float32) * pente + intercept
    if "PixelSpacing" not in ds:
        raise ValueError("PixelSpacing absent : impossible de mesurer en mm")
    dy, dx = (float(v) for v in ds.PixelSpacing)   # ordre DICOM : [lignes, colonnes]
    return hu, dy, dx, ds


def fenetrage(img, centre=40, largeur=400):
    """Ramène une plage de HU entre 0 et 255 pour l'affichage."""
    bas, haut = centre - largeur / 2, centre + largeur / 2
    return ((np.clip(img, bas, haut) - bas) / (haut - bas) * 255).astype(np.uint8)


def mesure_mi_hauteur(profil, centre, taille_pixel, recherche=30,
                      contraste_min=50, max_mm=25):
    """Mesure la largeur d'une structure sombre entourée de parois claires.

    Renvoie ((bord_gauche, bord_droit, largeur_mm), "ok"),
    ou (None, raison) si la mesure n'est pas fiable.
    """
    p = uniform_filter1d(profil.astype(np.float32), size=3)
    interieur = np.median(p[centre - 3:centre + 4])
    bords = []
    for sens in (-1, +1):
        zone = p[centre::sens][:recherche]
        i_pic = int(np.argmax(zone))
        if zone[i_pic] - interieur < contraste_min:
            return None, "pas de paroi nette d'un côté"
        seuil = (interieur + zone[i_pic]) / 2
        i_bord = int(np.argmax(zone[:i_pic + 1] >= seuil))
        bords.append(centre + sens * i_bord)
    g, d = bords
    largeur_mm = (d - g) * taille_pixel
    if largeur_mm > max_mm:
        return None, f"{largeur_mm:.1f} mm : invraisemblable"
    return (g, d, largeur_mm), "ok"


def surface_mm2(masque, dy, dx):
    """Surface d'un masque binaire en mm² (nombre de pixels × aire d'un pixel)."""
    return float(np.count_nonzero(masque)) * dy * dx


def seuil_mi_hauteur_local(hu, graine, recherche=30, strategie="min"):
    """Seuil à mi-hauteur entre l'intérieur d'une structure et ses parois (4 directions).

    strategie="min" : se cale sur la paroi la plus faible (prudent, évite les fuites).
    strategie="mediane" : se cale sur la paroi typique.
    Renvoie (seuil, interieur, parois).
    """
    y, x = graine
    interieur = float(np.median(hu[y - 3:y + 4, x - 3:x + 4]))
    profils = [hu[y, x::-1][:recherche], hu[y, x:][:recherche],
               hu[y::-1, x][:recherche], hu[y:, x][:recherche]]
    parois = [float(p.max()) for p in profils]
    ref = min(parois) if strategie == "min" else float(np.median(parois))
    return (interieur + ref) / 2, interieur, parois


def segmenter_depuis_graine(hu, graine, seuil, dy, dx, max_mm2=600, rayon_ouverture=2):
    """Croissance de région : pixels sous le seuil, reliés à la graine (4-connexité).

    rayon_ouverture : coupe les passages étroits (ex. foramen) par lesquels la région fuirait.
    Renvoie (masque, "ok"), ou (None, raison) si la segmentation n'est pas fiable.
    """
    from scipy import ndimage as ndi
    from skimage import measure, morphology

    sombre = hu < seuil
    if rayon_ouverture > 0:
        sombre = morphology.opening(sombre, morphology.disk(rayon_ouverture))
    etiquettes = measure.label(sombre, connectivity=1)
    lab = etiquettes[graine]
    if lab == 0:
        return None, "la graine n'est pas dans une zone sombre"
    masque = ndi.binary_fill_holes(etiquettes == lab)
    if masque[0, :].any() or masque[-1, :].any() or masque[:, 0].any() or masque[:, -1].any():
        return None, "la région touche le bord de l'image : fuite probable"
    s = surface_mm2(masque, dy, dx)
    if s > max_mm2:
        return None, f"{s:.0f} mm² : invraisemblable (fuite probable)"
    return masque, "ok"