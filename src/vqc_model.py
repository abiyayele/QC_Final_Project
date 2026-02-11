from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit.quantum_info import SparsePauliOp

from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.algorithms import NeuralNetworkRegressor
from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient

from qiskit_algorithms.optimizers import COBYLA


def _build_qnn(n_layers: int = 2) -> EstimatorQNN:
    n_qubits = 2

    x = ParameterVector("x", n_qubits)
    w = ParameterVector("w", 2 * n_qubits * n_layers)

    qc = QuantumCircuit(n_qubits)

    # Angle encoding
    for q in range(n_qubits):
        qc.ry(x[q], q)

    # Variational layers
    idx = 0
    for _ in range(n_layers):
        for q in range(n_qubits):
            qc.ry(w[idx], q)
            idx += 1
            qc.rz(w[idx], q)
            idx += 1
        qc.cx(0, 1)

    # Observable: (Z0 + Z1) / 2
    observable = (
        SparsePauliOp.from_list([("ZI", 0.5)]) +
        SparsePauliOp.from_list([("IZ", 0.5)])
    )

    # Explicit estimator + explicit param-shift gradient
    estimator = StatevectorEstimator()
    gradient = ParamShiftEstimatorGradient(estimator)

    qnn = EstimatorQNN(
        circuit=qc,
        input_params=list(x),
        weight_params=list(w),
        observables=observable,
        estimator=estimator,
        gradient=gradient,
    )
    return qnn


def make_vqc_regressor(n_layers: int = 2, maxiter: int = 300) -> NeuralNetworkRegressor:
    qnn = _build_qnn(n_layers=n_layers)
    optimizer = COBYLA(maxiter=maxiter)
    return NeuralNetworkRegressor(neural_network=qnn, optimizer=optimizer)
