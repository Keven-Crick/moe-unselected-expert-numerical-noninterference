/-
  Audit.lean — Complete `#print axioms` audit of all 42 public theorems in
  MoENoninterference:
    - 20 arithmetic foundation theorems (Format: 9, Checker: 11)
    - 22 paper-specific theorems (Interface: 15, Witness: 7)
-/
import Format
import Checker
import Interface
import Witness

-- Format.lean (9 theorems, namespace PW)
#print axioms PW.halfUnit
#print axioms PW.width
#print axioms PW.consecutive
#print axioms PW.scalarCliff
#print axioms PW.exceptional
#print axioms PW.integerExact
#print axioms PW.alphabet
#print axioms PW.group16
#print axioms PW.rowBudget

-- Checker.lean (11 theorems, namespace PW)
#print axioms PW.taps
#print axioms PW.exactPath
#print axioms PW.sharpMargin
#print axioms PW.marginCliff
#print axioms PW.block
#print axioms PW.wireList
#print axioms PW.deployed
#print axioms PW.guarded
#print axioms PW.bridge
#print axioms PW.hornSound
#print axioms PW.noSpoof

-- Interface.lean (15 theorems, namespace S5)
#print axioms S5.route_iff
#print axioms S5.pullback
#print axioms S5.allSteps
#print axioms S5.reachable
#print axioms S5.readOnly
#print axioms S5.selectedOnly
#print axioms S5.cells
#print axioms S5.denominator
#print axioms S5.renorm
#print axioms S5.early
#print axioms S5.shield
#print axioms S5.obstruction
#print axioms S5.radial
#print axioms S5.eps
#print axioms S5.scaleMid

-- Witness.lean (7 theorems, namespace GB10)
#print axioms GB10.flip
#print axioms GB10.strict
#print axioms GB10.nibbles
#print axioms GB10.erasedColumn
#print axioms GB10.dyadic
#print axioms GB10.quiet
#print axioms GB10.power
