#include "opcodes.h"

.global arithmetic
.type arithmetic, @function
arithmetic:
    // op=r24, left=r23:r22, right=r21:r20, result=r19:r18.
    push r28
    push r29
    movw r28,r18
    cpi r24,LOAD
    breq .Lload
    cpi r24,ADD
    breq .Ladd
    cpi r24,SUB
    breq .Lsub
    cpi r24,MUL
    breq .Lmul
    cpi r24,DIV
    breq .Ldivision
    cpi r24,MOD
    brne .Lbad
.Ldivision:
    mov r25,r20
    or r25,r21
    breq .Lzero
    cpi r23,0x80
    brne .Lsafe_divide
    tst r22
    brne .Lsafe_divide
    cpi r20,0xff
    brne .Lsafe_divide
    cpi r21,0xff
    breq .Loverflow
.Lsafe_divide:
    push r24
    movw r24,r22
    movw r22,r20
    call __divmodhi4
    pop r20
    cpi r20,MOD
    brne .Lstore
    movw r22,r24
    rjmp .Lstore
.Lload:
    movw r22,r20
    rjmp .Lstore
.Ladd:
    add r22,r20
    adc r23,r21
    brvs .Loverflow
    rjmp .Lstore
.Lsub:
    sub r22,r20
    sbc r23,r21
    brvs .Loverflow
    rjmp .Lstore
.Lmul:
    movw r18,r22
    movw r26,r20
    call __mulhisi3
    clr r20
    sbrc r23,7
    com r20
    cp r24,r20
    cpc r25,r20
    brne .Loverflow
.Lstore:
    st Y,r22
    std Y+1,r23
    ldi r24,OK
    rjmp .Lreturn
.Lzero:
    ldi r24,ZERO
    rjmp .Lreturn
.Loverflow:
    ldi r24,OVERFLOW
    rjmp .Lreturn
.Lbad:
    ldi r24,BAD_CODE
.Lreturn:
    clr r1
    pop r29
    pop r28
    ret
.size arithmetic,.-arithmetic

.global vm_run
.type vm_run, @function
vm_run:
    // Y points to VM, r17:r16 to Program, r15:r14 to Program.length.
    push r14
    push r15
    push r16
    push r17
    push r28
    push r29
    movw r28,r24
    movw r16,r22
    movw r30,r22
    adiw r30,48
    adiw r30,48
    movw r14,r30
.Linstruction:
    ldd r18,Y+6
    cpi r18,94
    brlo 1f
    rjmp .Linvalid
1:
    movw r30,r14
    ld r19,Z
    mov r20,r18
    subi r20,-3
    cp r19,r20
    brlo .Linvalid
    std Y+6,r20
    movw r30,r16
    add r30,r18
    adc r31,r1
    ld r24,Z+
    ld r20,Z+
    ld r21,Z
    cpi r24,HALT
    breq .Lhalt
    cpi r24,OUT
    breq .Loutput
    cpi r24,IN
    breq .Linput
    cpi r24,STORE
    breq .Lstore_slot
    cpi r24,LOAD+SLOT
    brlo .Lcalculate
    cpi r24,MOD+SLOT+1
    brsh .Linvalid
    rcall .Lslot_pointer
    subi r24,SLOT
    ld r20,Z+
    ld r21,Z
.Lcalculate:
    ld r22,Y
    ldd r23,Y+1
    movw r18,r28
    call arithmetic
    tst r24
    breq .Linstruction
    rjmp .Lvm_return
.Lstore_slot:
    rcall .Lslot_pointer
    ld r20,Y
    ldd r21,Y+1
    st Z+,r20
    st Z,r21
    rjmp .Linstruction
.Linput:
    rcall .Lslot_pointer
    std Y+7,r20
    ldi r24,WAIT
    rjmp .Lvm_return
.Loutput:
    ld r20,Y
    ldd r21,Y+1
    std Y+8,r20
    std Y+9,r21
    rjmp .Linstruction
.Lhalt:
    ldi r24,DONE
    rjmp .Lvm_return
.Lslot_pointer:
    cpi r20,2
    brsh .Lbad_slot
    tst r21
    brne .Lbad_slot
    movw r30,r28
    adiw r30,2
    tst r20
    breq .Lslot_ready
    adiw r30,2
.Lslot_ready:
    ret
.Lbad_slot:
    pop r0
    pop r0
.Linvalid:
    ldi r24,BAD_CODE
.Lvm_return:
    pop r29
    pop r28
    pop r17
    pop r16
    pop r15
    pop r14
    ret
.size vm_run,.-vm_run
