# NeuroCPU-8 V3.1.1 supported commands

The release accepts the V1 command language in the [original handoff](HANDOFF.md) and the additional forms below. Enter the words on the existing multi-tap keypad and press #. In the templates, x and y mean operands in order of appearance. Use signed 16-bit integers or an initialized variable a or b where an operand is allowed. RSUB, RDIV and RMOD reverse the two operands.

An input can be up to 95 characters. Use up to three computational clauses, with one initial clause and up to two continuations. Join them with then, and then or an unambiguous and. A continuation operates on the running result. Use set a to or set b to with a literal to initialize variables before use. Known leading context includes please, please calculate, for my homework, could you find, what is and help me calculate.

To save a reusable program, start with make a program that, create a program that, write a program that or i need a program that. Enter the prompted inputs after submission. Press D to rerun with fresh inputs. Program bodies refer to the prompted inputs in the order described by the request.

| Try this | Expected result |
|---|---:|
| please increase 12 by 5 | 17 |
| add 12 and 5 then triple the result | 51 |
| 5 plus 7 then triple the result | 36 |
| subtract 7 from 9 then halve the result | 1 |
| set a to 4 then increase a by 3 then triple it | 21 |
| halve 18 and add 1 then triple the answer | 30 |
| create a program that divides the second number by the first then triple it | 12 with inputs 3 and 12 |

The structural guard rejects unsupported operations, negation, alternatives, conditionals, missing operands, uninitialized variables and extra instructions. Division by zero and overflow use the original runtime errors. Use the documented forms for physical testing.

## First clause

| Operation | Forms |
|---|---|
| ADD | `increase x by y`, `find the sum of x and y`, `combine x with y`, `the total of x and y`, `sum x and y`, `give the sum of x and y`, `add x and y together`, `total x and y`, `increase x by an amount of y`, `put x and y together`, `add x and y`, `x plus y`, `add x to y`, `the sum of x and y`, `the sum of x plus y`, `add up x and y` |
| SUB | `decrease x by y`, `x reduced by y`, `lower x by y`, `x with y removed`, `x minus y`, `reduce x by y` |
| RSUB | `remove x from y`, `take x away from y`, `x less than y`, `take x off y`, `subtract x away from y`, `x fewer than y`, `what remains after taking x from y`, `subtract x from y`, `deduct x from y` |
| MUL | `find the product of x and y`, `multiply x with y`, `give the product of x and y`, `take x groups of y`, `scale x by a factor of y`, `multiply x by y`, `x times y`, `the product of x and y`, `product of x and y`, `get the product of x and y` |
| DIV | `find the quotient of x and y`, `calculate the quotient of x over y`, `divide x into y equal groups`, `get the quotient when x is divided by y`, `divide x by y`, `x over y`, `the quotient of x over y`, `the quotient of x and y`, `split x into y equal parts` |
| RDIV | `divide x into y`, `how many groups of x fit in y`, `use x as divisor for y`, `with x as divisor divide y`, `how many times does x go into y` |
| MOD | `find the remainder of x divided by y`, `what remains when x is divided by y`, `remainder of x modulo y`, `give the remainder after dividing x by y`, `take x modulo y`, `x mod y`, `x modulo y`, `remainder when x is divided by y`, `the remainder of x divided by y` |
| DOUBLE | `double x`, `take twice x`, `make x twice as large`, `double the number x`, `twice x` |
| TRIPLE | `triple x`, `take three times x`, `make x three times as large`, `triple the number x`, `three times x` |
| HALF | `halve x`, `take half the value of x`, `cut x in half`, `half of x`, `take half of x` |
| RMOD | `give the remainder using x as divisor for y`, `with x as modulus find the remainder of y` |

## Reusable program body

| Operation | Forms |
|---|---|
| ADD | `finds the sum of two inputs`, `finds the sum of two numbers`, `adds two numbers`, `add two numbers`, `adds two inputs`, `adds the first number to the second`, `returns the sum of its inputs` |
| MUL | `multiplies two numbers`, `returns the product of its inputs`, `multiply two numbers`, `multiplies two inputs`, `finds the product of two numbers` |
| DIV | `divides the first number by the second`, `returns the quotient of its inputs`, `divide two numbers`, `divides two numbers`, `divides the first input by the second` |
| SUB | `subtracts the second value from the first`, `subtract two numbers`, `subtracts two numbers`, `subtracts the second number from the first` |
| RSUB | `subtracts the first value from the second`, `subtracts the first number from the second` |
| RDIV | `divides the second number by the first` |
| MOD | `finds the remainder of the first number divided by the second` |

## Continuation

| Operation | Forms |
|---|---|
| ADD | `add x`, `increase the result by x`, `increase it by x` |
| SUB | `subtract x`, `decrease the result by x`, `decrease it by x` |
| MUL | `multiply by x`, `multiply the answer by x`, `multiply it by x` |
| DIV | `divide by x`, `divide the answer by x`, `divide it by x` |
| MOD | `mod x` |
| DOUBLE | `double the result`, `doubles the result`, `double the answer`, `double it` |
| TRIPLE | `triple the result`, `triples the result`, `triple the answer`, `triple it` |
| HALF | `halve the result`, `halves the result`, `halve the answer`, `halve it` |
