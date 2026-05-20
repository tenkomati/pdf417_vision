from __future__ import annotations


class ChecksumError(ValueError):
    pass


class ModulusGF:
    def __init__(self, modulus: int, generator: int) -> None:
        self.modulus = modulus
        self.exp_table = [0] * modulus
        self.log_table = [0] * modulus
        x = 1
        for i in range(modulus):
            self.exp_table[i] = x
            x = (x * generator) % modulus
        for i in range(modulus - 1):
            self.log_table[self.exp_table[i]] = i
        self.zero = ModulusPoly(self, [0])
        self.one = ModulusPoly(self, [1])

    def build_monomial(self, degree: int, coefficient: int) -> "ModulusPoly":
        if degree < 0:
            raise ValueError("degree must be >= 0")
        if coefficient == 0:
            return self.zero
        coeffs = [0] * (degree + 1)
        coeffs[0] = coefficient
        return ModulusPoly(self, coeffs)

    def add(self, a: int, b: int) -> int:
        return (a + b) % self.modulus

    def subtract(self, a: int, b: int) -> int:
        return (self.modulus + a - b) % self.modulus

    def exp(self, a: int) -> int:
        return self.exp_table[a]

    def log(self, a: int) -> int:
        if a == 0:
            raise ValueError("log(0) is undefined")
        return self.log_table[a]

    def inverse(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("inverse(0) is undefined")
        return self.exp_table[self.modulus - self.log_table[a] - 1]

    def multiply(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp_table[(self.log_table[a] + self.log_table[b]) % (self.modulus - 1)]

    def size(self) -> int:
        return self.modulus


class ModulusPoly:
    def __init__(self, field: ModulusGF, coefficients: list[int]) -> None:
        if not coefficients:
            raise ValueError("coefficients cannot be empty")
        self.field = field
        coeffs = coefficients
        if len(coeffs) > 1 and coeffs[0] == 0:
            first_non_zero = 1
            while first_non_zero < len(coeffs) and coeffs[first_non_zero] == 0:
                first_non_zero += 1
            coeffs = [0] if first_non_zero == len(coeffs) else coeffs[first_non_zero:]
        self.coefficients = coeffs

    def degree(self) -> int:
        return len(self.coefficients) - 1

    def is_zero(self) -> bool:
        return self.coefficients[0] == 0

    def coefficient(self, degree: int) -> int:
        return self.coefficients[len(self.coefficients) - 1 - degree]

    def evaluate_at(self, a: int) -> int:
        if a == 0:
            return self.coefficient(0)
        if a == 1:
            total = 0
            for coefficient in self.coefficients:
                total = self.field.add(total, coefficient)
            return total
        result = self.coefficients[0]
        for coefficient in self.coefficients[1:]:
            result = self.field.add(self.field.multiply(a, result), coefficient)
        return result

    def add(self, other: "ModulusPoly") -> "ModulusPoly":
        if self.field is not other.field:
            raise ValueError("field mismatch")
        if self.is_zero():
            return other
        if other.is_zero():
            return self

        smaller = self.coefficients
        larger = other.coefficients
        if len(smaller) > len(larger):
            smaller, larger = larger, smaller
        diff = len(larger) - len(smaller)
        result = larger[:diff]
        for i in range(diff, len(larger)):
            result.append(self.field.add(smaller[i - diff], larger[i]))
        return ModulusPoly(self.field, result)

    def negative(self) -> "ModulusPoly":
        return ModulusPoly(self.field, [self.field.subtract(0, c) for c in self.coefficients])

    def subtract(self, other: "ModulusPoly") -> "ModulusPoly":
        return self.add(other.negative())

    def multiply(self, other: "ModulusPoly | int") -> "ModulusPoly":
        if isinstance(other, int):
            scalar = other
            if scalar == 0:
                return self.field.zero
            if scalar == 1:
                return self
            return ModulusPoly(self.field, [self.field.multiply(c, scalar) for c in self.coefficients])

        if self.field is not other.field:
            raise ValueError("field mismatch")
        if self.is_zero() or other.is_zero():
            return self.field.zero

        product = [0] * (len(self.coefficients) + len(other.coefficients) - 1)
        for i, a_coeff in enumerate(self.coefficients):
            for j, b_coeff in enumerate(other.coefficients):
                product[i + j] = self.field.add(
                    product[i + j],
                    self.field.multiply(a_coeff, b_coeff),
                )
        return ModulusPoly(self.field, product)

    def multiply_by_monomial(self, degree: int, coefficient: int) -> "ModulusPoly":
        if degree < 0:
            raise ValueError("degree must be >= 0")
        if coefficient == 0:
            return self.field.zero
        product = [self.field.multiply(c, coefficient) for c in self.coefficients] + [0] * degree
        return ModulusPoly(self.field, product)


PDF417_GF = ModulusGF(929, 3)


class ErrorCorrection:
    def __init__(self) -> None:
        self.field = PDF417_GF

    def decode(self, received: list[int], num_ec_codewords: int, erasures: list[int] | None = None) -> int:
        poly = ModulusPoly(self.field, received)
        syndromes = [0] * num_ec_codewords
        has_error = False
        for i in range(num_ec_codewords, 0, -1):
            value = poly.evaluate_at(self.field.exp(i))
            syndromes[num_ec_codewords - i] = value
            if value != 0:
                has_error = True
        if not has_error:
            return 0

        if erasures:
            # Placeholder to keep API compatible. We will add erasure-weighted solving later.
            pass

        syndrome = ModulusPoly(self.field, syndromes)
        sigma, omega = self._run_euclidean_algorithm(
            self.field.build_monomial(num_ec_codewords, 1),
            syndrome,
            num_ec_codewords,
        )
        error_locations = self._find_error_locations(sigma)
        error_magnitudes = self._find_error_magnitudes(omega, sigma, error_locations)

        for i, location in enumerate(error_locations):
            position = len(received) - 1 - self.field.log(location)
            if position < 0:
                raise ChecksumError("Invalid error location.")
            received[position] = self.field.subtract(received[position], error_magnitudes[i])
        return len(error_locations)

    def _run_euclidean_algorithm(
        self,
        a: ModulusPoly,
        b: ModulusPoly,
        r_degree: int,
    ) -> tuple[ModulusPoly, ModulusPoly]:
        if a.degree() < b.degree():
            a, b = b, a

        r_last = a
        r = b
        t_last = self.field.zero
        t = self.field.one

        while r.degree() >= r_degree / 2:
            r_last_last = r_last
            t_last_last = t_last
            r_last = r
            t_last = t

            if r_last.is_zero():
                raise ChecksumError("Euclidean algorithm terminated unexpectedly.")

            r = r_last_last
            q = self.field.zero
            denom_leading_term = r_last.coefficient(r_last.degree())
            dlt_inverse = self.field.inverse(denom_leading_term)
            while r.degree() >= r_last.degree() and not r.is_zero():
                degree_diff = r.degree() - r_last.degree()
                scale = self.field.multiply(r.coefficient(r.degree()), dlt_inverse)
                q = q.add(self.field.build_monomial(degree_diff, scale))
                r = r.subtract(r_last.multiply_by_monomial(degree_diff, scale))

            t = q.multiply(t_last).subtract(t_last_last).negative()

        sigma_tilde_at_zero = t.coefficient(0)
        if sigma_tilde_at_zero == 0:
            raise ChecksumError("Sigma tilde at zero is invalid.")

        inverse = self.field.inverse(sigma_tilde_at_zero)
        sigma = t.multiply(inverse)
        omega = r.multiply(inverse)
        return sigma, omega

    def _find_error_locations(self, error_locator: ModulusPoly) -> list[int]:
        num_errors = error_locator.degree()
        result: list[int] = []
        for i in range(1, self.field.size()):
            if len(result) >= num_errors:
                break
            if error_locator.evaluate_at(i) == 0:
                result.append(self.field.inverse(i))
        if len(result) != num_errors:
            raise ChecksumError("Error locator degree does not match roots found.")
        return result

    def _find_error_magnitudes(
        self,
        error_evaluator: ModulusPoly,
        error_locator: ModulusPoly,
        error_locations: list[int],
    ) -> list[int]:
        degree = error_locator.degree()
        if degree < 1:
            return []

        derivative_coeffs = [0] * degree
        for i in range(1, degree + 1):
            derivative_coeffs[degree - i] = self.field.multiply(i, error_locator.coefficient(i))
        formal_derivative = ModulusPoly(self.field, derivative_coeffs)

        result: list[int] = []
        for location in error_locations:
            xi_inverse = self.field.inverse(location)
            numerator = self.field.subtract(0, error_evaluator.evaluate_at(xi_inverse))
            denominator = self.field.inverse(formal_derivative.evaluate_at(xi_inverse))
            result.append(self.field.multiply(numerator, denominator))
        return result
