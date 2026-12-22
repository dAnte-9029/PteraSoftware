"""Kratos component probes. Use initialized elements and a shared translation node."""

import numpy as np
import KratosMultiphysics as K
import KratosMultiphysics.StructuralMechanicsApplication as S
import KratosMultiphysics.ConstitutiveLawsApplication as L
from fem import section


def probe():
    model = K.Model()
    mp = model.CreateModelPart("probe")
    mp.ProcessInfo[K.DOMAIN_SIZE] = 3
    for v in [
        K.DISPLACEMENT,
        K.ROTATION,
        K.REACTION,
        K.REACTION_MOMENT,
        K.VOLUME_ACCELERATION,
        K.VELOCITY,
        K.ANGULAR_VELOCITY,
        K.ACCELERATION,
        K.ANGULAR_ACCELERATION,
        S.POINT_LOAD,
        S.POINT_MOMENT,
    ]:
        mp.AddNodalSolutionStepVariable(v)
    for i, x in enumerate([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 1):
        n = mp.CreateNewNode(i, *x)
        for name in ("DISPLACEMENT", "ROTATION"):
            for ax in "XYZ":
                n.AddDof(getattr(K, name + "_" + ax))

    def matrices(elem):
        elem.Initialize(mp.ProcessInfo)
        k = K.Matrix()
        r = K.Vector()
        elem.CalculateLocalSystem(k, r, mp.ProcessInfo)
        return np.array(k), np.array(r)

    for i, d in enumerate([[0.009, 0.006], [0.007, 0]], 1):
        p = mp.CreateNewProperties(i)
        A, I = section(d)
        E = 7e10
        nu = 0.25
        for key, value in [
            (K.YOUNG_MODULUS, E),
            (K.DENSITY, 1600.0),
            (S.CROSS_AREA, A),
            (K.POISSON_RATIO, nu),
            (S.I22, I),
            (S.I33, I),
            (S.TORSIONAL_INERTIA, 2 * I),
            (K.CONSTITUTIVE_LAW, S.LinearElastic3DLaw()),
        ]:
            p.SetValue(key, value)
        e = mp.CreateNewElement("CrBeamElement3D2N", i, [1, 2], p)
        k, r = matrices(e)
        ratios = np.diag(np.linalg.inv(k[6:, 6:]))[[2, 3]] * [
            3 * E * I,
            E * I / (1 + nu),
        ]
        print("beam bending/torsion", ratios)
        np.testing.assert_allclose(ratios, 1, rtol=1e-6)
    p = mp.CreateNewProperties(3)
    for key, value in [
        (K.THICKNESS, 0.001),
        (K.DENSITY, 900.0),
        (K.YOUNG_MODULUS_X, 20e6),
        (K.YOUNG_MODULUS_Y, 10e6),
        (K.POISSON_RATIO_XY, 0.2),
        (K.SHEAR_MODULUS_XY, 4e6),
        (K.CONSTITUTIVE_LAW, L.LinearElasticOrthotropic2DLaw()),
        (S.PRESTRESS_VECTOR, K.Vector([2000.0, 2000.0, 0.0])),
    ]:
        p.SetValue(key, value)
    el = mp.CreateNewElement("MembraneElement3D3N", 3, [1, 2, 3], p)
    km, f = matrices(el)
    print("membrane", km.diagonal(), f)
    assert np.isclose(km[5, 5], 1.0) and km[3, 3] > 1.8 * km[7, 7]
    # Fixed beam root and third vertex. Apply displacement and velocity at common node.
    node = mp.GetNode(2)
    node.SetSolutionStepValue(K.DISPLACEMENT_Z, 1.0e-6)
    node.SetSolutionStepValue(K.VELOCITY_Z, 0.1)
    node.Z = node.Z0 + 1.0e-6
    node.SetSolutionStepValue(S.POINT_LOAD_Z, 0.002)
    _, fm = matrices(el)
    _, fb = matrices(e)
    print(
        "shared node",
        node.Z,
        node.GetSolutionStepValue(K.VELOCITY_Z),
        node.GetSolutionStepValue(S.POINT_LOAD_Z),
        fb[8],
        fm[5],
    )
    assert fb[8] < 0 and fm[5] < 0


if __name__ == "__main__":
    probe()
