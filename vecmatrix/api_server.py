#!/usr/bin/env python3
"""
VecMatrix API Server
====================

A REST API server for vector and matrix operations.
Provides JSON-based interface for integration with other systems.

Usage:
    vecmatrix-server [--host HOST] [--port PORT]

Endpoints:
    POST /vector/<operation>  - Vector operations
    POST /matrix/<operation>  - Matrix operations
    POST /utility/<operation> - Utility operations
    GET  /operations          - List all available operations
    GET  /health              - Health check

Environment configuration:
    VECMATRIX_MAX_BODY_BYTES  - Maximum request body size in bytes (default: 1048576 / 1 MB)
    VECMATRIX_MAX_DIM         - Maximum vector length or matrix row/col dimension (default: 256)

Author: Michael L. McKnight (ML), ML Innovations Research Lab
Contributor: Korg (AI assistant, Grok Bot)
Version: 2.2.0
"""

import os
import sys
import json
from pathlib import Path
from typing import Any, Dict
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
import argparse
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from .core import (
    Vector, Matrix, VecMatrixError,
    tensor_product, gram_schmidt, matrix_power, matrix_exp, matrix_log
)


class PayloadTooLargeError(Exception):
    """Raised when an HTTP request body exceeds MAX_BODY_BYTES."""


class APIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for VecMatrix API"""

    MAX_BODY_BYTES = int(os.environ.get("VECMATRIX_MAX_BODY_BYTES", 1_048_576))
    MAX_DIM = int(os.environ.get("VECMATRIX_MAX_DIM", 256))

    # Available operations
    VECTOR_OPS = [
        'add', 'subtract', 'scale', 'dot', 'cross', 'norm', 'normalize',
        'project_onto', 'angle_between', 'distance_to', 'is_orthogonal_to'
    ]

    MATRIX_OPS = [
        'add', 'subtract', 'multiply', 'transpose', 'conjugate', 'adjoint',
        'det', 'trace', 'rank', 'inverse', 'pseudoinverse', 'eigenvalues',
        'eigenvectors', 'svd', 'qr', 'lu', 'cholesky', 'solve', 'lstsq',
        'nullspace', 'columnspace', 'rowspace', 'condition_number',
        'is_square', 'is_symmetric', 'is_hermitian', 'is_orthogonal',
        'is_positive_definite', 'frobenius_norm', 'identity', 'zeros',
        'ones', 'random'
    ]

    UTILITY_OPS = [
        'tensor_product', 'gram_schmidt', 'matrix_power', 'matrix_exp', 'matrix_log'
    ]

    def _set_headers(self, status_code: int = 200, content_type: str = 'application/json'):
        """Set response headers"""
        self.send_response(status_code)
        self.send_header('Content-Type', content_type)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def _send_json(self, data: Dict, status_code: int = 200):
        """Send JSON response"""
        self._set_headers(status_code)
        self.wfile.write(json.dumps(data, indent=2).encode())

    def _send_error(self, message: str, status_code: int = 400):
        """Send error response"""
        self._send_json({
            'error': message,
            'status': 'error'
        }, status_code)

    def _check_vector_dim(self, vec: Any):
        if isinstance(vec, (list, tuple)) and len(vec) > self.MAX_DIM:
            raise ValueError(
                f"Vector length {len(vec)} exceeds maximum allowed dimension ({self.MAX_DIM})"
            )

    def _check_matrix_dim(self, mat: Any):
        if isinstance(mat, (list, tuple)):
            if len(mat) > self.MAX_DIM:
                raise ValueError(
                    f"Matrix rows ({len(mat)}) exceed maximum allowed dimension ({self.MAX_DIM})"
                )
            for row in mat:
                if isinstance(row, (list, tuple)) and len(row) > self.MAX_DIM:
                    raise ValueError(
                        f"Matrix columns ({len(row)}) exceed maximum allowed dimension ({self.MAX_DIM})"
                    )

    def _check_factory_dim(self, *dims: Any):
        for d in dims:
            if not isinstance(d, int) or isinstance(d, bool) or d <= 0:
                raise ValueError(f"Dimension must be a positive integer, got {d!r}")
            if d > self.MAX_DIM:
                raise ValueError(
                    f"Requested dimension {d} exceeds maximum allowed dimension ({self.MAX_DIM})"
                )

    def _parse_request_body(self) -> Dict:
        """Parse JSON request body with size limit enforcement."""
        raw_len = self.headers.get('Content-Length', '0')
        try:
            content_length = int(raw_len)
        except ValueError:
            raise ValueError(f"Invalid Content-Length header: {raw_len!r}")
        if content_length < 0:
            raise ValueError("Content-Length cannot be negative")
        if content_length > self.MAX_BODY_BYTES:
            raise PayloadTooLargeError(
                f"Request body ({content_length} bytes) exceeds limit of {self.MAX_BODY_BYTES} bytes"
            )
        if content_length == 0:
            return {}

        body = self.rfile.read(content_length)
        if len(body) > self.MAX_BODY_BYTES:
            raise PayloadTooLargeError(
                f"Request body exceeds limit of {self.MAX_BODY_BYTES} bytes"
            )
        try:
            parsed = json.loads(body.decode('utf-8'))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}")
        if not isinstance(parsed, dict):
            raise ValueError("Request JSON body must be an object")
        return parsed

    def _serialize_scalar(self, x: Any) -> Any:
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if isinstance(x, (int, np.integer)):
            return int(x)
        if isinstance(x, (float, np.floating)):
            return float(x)
        if isinstance(x, (complex, np.complexfloating)):
            if abs(float(x.imag)) < 1e-12:
                return float(x.real)
            return {'real': float(x.real), 'imag': float(x.imag)}
        return str(x)

    def _serialize_result(self, result: Any) -> Any:
        """Serialize result for JSON response"""
        if isinstance(result, Vector):
            return {
                'type': 'vector',
                'mode': result.mode,
                'shape': [len(result)],
                'data': [self._serialize_scalar(x) for x in result.to_list()]
            }
        elif isinstance(result, Matrix):
            return {
                'type': 'matrix',
                'mode': result.mode,
                'shape': list(result.shape),
                'data': [[self._serialize_scalar(x) for x in row] for row in result.to_list()]
            }
        elif isinstance(result, np.ndarray):
            return [self._serialize_result(x) for x in result.tolist()]
        elif isinstance(result, list):
            return [self._serialize_result(x) for x in result]
        elif isinstance(result, tuple):
            return [self._serialize_result(x) for x in result]
        elif isinstance(result, dict):
            return {str(k): str(v) for k, v in result.items()}
        elif isinstance(result, (bool, np.bool_, int, np.integer, float, np.floating, complex, np.complexfloating)):
            return self._serialize_scalar(result)
        else:
            try:
                import sympy as sp
                if isinstance(result, (sp.Expr, sp.Basic)):
                    return str(result)
            except Exception:
                pass
            return str(result)

    def _execute_vector_op(self, operation: str, data: Dict) -> Any:
        """Execute vector operation"""
        symbolic = data.get('symbolic', False)
        args = data.get('args', [])

        if operation in ['norm', 'normalize']:
            if len(args) != 1:
                raise ValueError(f"{operation} requires 1 vector")
            self._check_vector_dim(args[0])
            v = Vector(args[0], symbolic=symbolic)
            return getattr(v, operation)()

        elif operation in ['add', 'subtract', 'dot', 'cross', 'project_onto',
                          'angle_between', 'distance_to', 'is_orthogonal_to']:
            if len(args) != 2:
                raise ValueError(f"{operation} requires 2 vectors")
            self._check_vector_dim(args[0])
            self._check_vector_dim(args[1])
            v1 = Vector(args[0], symbolic=symbolic)
            v2 = Vector(args[1], symbolic=symbolic)
            return getattr(v1, operation)(v2)

        elif operation == 'scale':
            if len(args) != 2:
                raise ValueError("scale requires 1 vector and 1 scalar")
            self._check_vector_dim(args[0])
            v = Vector(args[0], symbolic=symbolic)
            scalar = args[1]
            return v.scale(scalar)

        else:
            raise ValueError(f"Unknown operation: {operation}")

    def _execute_matrix_op(self, operation: str, data: Dict) -> Any:
        """Execute matrix operation"""
        symbolic = data.get('symbolic', False)
        args = data.get('args', [])

        # Factory methods
        if operation in ['identity', 'zeros', 'ones']:
            if operation == 'identity':
                n = args[0]
                self._check_factory_dim(n)
                return Matrix.identity(n, symbolic=symbolic)
            else:
                rows, cols = args[0], args[1]
                self._check_factory_dim(rows, cols)
                if operation == 'zeros':
                    return Matrix.zeros(rows, cols, symbolic=symbolic)
                else:
                    return Matrix.ones(rows, cols, symbolic=symbolic)
        elif operation == 'random':
            rows, cols = args[0], args[1]
            self._check_factory_dim(rows, cols)
            return Matrix.random(rows, cols)

        # Single matrix operations
        elif operation in ['transpose', 'conjugate', 'adjoint', 'det', 'trace',
                          'rank', 'inverse', 'pseudoinverse', 'eigenvalues',
                          'eigenvectors', 'svd', 'qr', 'lu', 'cholesky',
                          'nullspace', 'columnspace', 'rowspace', 'condition_number',
                          'is_square', 'is_symmetric', 'is_hermitian', 'is_orthogonal',
                          'is_positive_definite', 'frobenius_norm']:
            if len(args) != 1:
                raise ValueError(f"{operation} requires 1 matrix")
            self._check_matrix_dim(args[0])
            m = Matrix(args[0], symbolic=symbolic)
            return getattr(m, operation)()

        # Two argument operations
        elif operation in ['add', 'subtract', 'multiply']:
            if len(args) != 2:
                raise ValueError(f"{operation} requires 2 arguments")
            self._check_matrix_dim(args[0])
            m1 = Matrix(args[0], symbolic=symbolic)

            if isinstance(args[1], (list, tuple)):
                if args[1] and isinstance(args[1][0], (list, tuple)):
                    self._check_matrix_dim(args[1])
                    m2 = Matrix(args[1], symbolic=symbolic)
                else:
                    self._check_vector_dim(args[1])
                    m2 = Vector(args[1], symbolic=symbolic)
            else:
                m2 = args[1]

            return getattr(m1, operation)(m2)

        elif operation in ['solve', 'lstsq']:
            if len(args) != 2:
                raise ValueError(f"{operation} requires 1 matrix and 1 vector")
            self._check_matrix_dim(args[0])
            self._check_vector_dim(args[1])
            m = Matrix(args[0], symbolic=symbolic)
            b = Vector(args[1], symbolic=symbolic)
            return getattr(m, operation)(b)

        else:
            raise ValueError(f"Unknown operation: {operation}")

    def _execute_utility_op(self, operation: str, data: Dict) -> Any:
        """Execute utility operation"""
        symbolic = data.get('symbolic', False)
        args = data.get('args', [])

        if operation == 'tensor_product':
            if len(args) != 2:
                raise ValueError("tensor_product requires 2 vectors")
            self._check_vector_dim(args[0])
            self._check_vector_dim(args[1])
            v1 = Vector(args[0], symbolic=symbolic)
            v2 = Vector(args[1], symbolic=symbolic)
            return tensor_product(v1, v2)

        elif operation == 'gram_schmidt':
            if len(args) > self.MAX_DIM:
                raise ValueError(f"Too many vectors ({len(args)}); max is {self.MAX_DIM}")
            for v in args:
                self._check_vector_dim(v)
            vectors = [Vector(v, symbolic=symbolic) for v in args]
            return gram_schmidt(vectors)

        elif operation == 'matrix_power':
            if len(args) != 2:
                raise ValueError("matrix_power requires 1 matrix and 1 integer")
            self._check_matrix_dim(args[0])
            m = Matrix(args[0], symbolic=symbolic)
            n = int(args[1])
            return matrix_power(m, n)

        elif operation == 'matrix_exp':
            if len(args) != 1:
                raise ValueError("matrix_exp requires 1 matrix")
            self._check_matrix_dim(args[0])
            m = Matrix(args[0], symbolic=symbolic)
            return matrix_exp(m)

        elif operation == 'matrix_log':
            if len(args) != 1:
                raise ValueError("matrix_log requires 1 matrix")
            self._check_matrix_dim(args[0])
            m = Matrix(args[0], symbolic=symbolic)
            return matrix_log(m)

        else:
            raise ValueError(f"Unknown operation: {operation}")

    def do_GET(self):
        """Handle GET requests"""
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/health':
            self._send_json({
                'status': 'healthy',
                'version': '2.2.0',
                'limits': {
                    'max_body_bytes': self.MAX_BODY_BYTES,
                    'max_dim': self.MAX_DIM,
                },
            })

        elif path == '/operations':
            self._send_json({
                'vector_operations': self.VECTOR_OPS,
                'matrix_operations': self.MATRIX_OPS,
                'utility_operations': self.UTILITY_OPS
            })

        else:
            self._send_error('Not found', 404)

    def do_POST(self):
        """Handle POST requests"""
        try:
            parsed = urlparse(self.path)
            path_parts = [p for p in parsed.path.split('/') if p]

            if len(path_parts) != 2:
                self._send_error('Invalid path format. Use: /<type>/<operation>')
                return

            obj_type, operation = path_parts
            data = self._parse_request_body()

            # Execute operation
            if obj_type == 'vector':
                if operation not in self.VECTOR_OPS:
                    self._send_error(f'Unknown vector operation: {operation}')
                    return
                result = self._execute_vector_op(operation, data)

            elif obj_type == 'matrix':
                if operation not in self.MATRIX_OPS:
                    self._send_error(f'Unknown matrix operation: {operation}')
                    return
                result = self._execute_matrix_op(operation, data)

            elif obj_type == 'utility':
                if operation not in self.UTILITY_OPS:
                    self._send_error(f'Unknown utility operation: {operation}')
                    return
                result = self._execute_utility_op(operation, data)

            else:
                self._send_error(f'Unknown object type: {obj_type}')
                return

            # Send response
            self._send_json({
                'status': 'success',
                'result': self._serialize_result(result)
            })

        except PayloadTooLargeError as e:
            self._send_error(str(e), 413)
        except (VecMatrixError, ValueError, TypeError, NotImplementedError) as e:
            self._send_error(str(e), 400)
        except Exception as e:
            self._send_error(f'Internal server error: {str(e)}', 500)

    def do_OPTIONS(self):
        """Handle CORS preflight requests"""
        self._set_headers(200)

    def log_message(self, format, *args):
        """Custom logging"""
        print(f"[{self.log_date_time_string()}] {format % args}")


def run_server(host: str = 'localhost', port: int = 8000):
    """Run the VecMatrix API server"""
    server_address = (host, port)
    httpd = HTTPServer(server_address, APIHandler)

    print("VecMatrix API Server v2.2.0")
    print("=" * 40)
    print(f"Server running at http://{host}:{port}")
    print(f"Limits: max_body_bytes={APIHandler.MAX_BODY_BYTES}, max_dim={APIHandler.MAX_DIM}")
    print("Press Ctrl+C to stop\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.shutdown()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='VecMatrix REST API Server')
    parser.add_argument('--host', default='localhost', help='Host to bind to (default: localhost)')
    parser.add_argument('--port', type=int, default=8000, help='Port to bind to (default: 8000)')

    args = parser.parse_args()
    run_server(args.host, args.port)


if __name__ == '__main__':
    main()
