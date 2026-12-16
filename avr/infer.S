#include "model_dims.h"

.global infer
.type infer, @function
infer:
    push r16
    push r17
    push r28
    push r29
    movw r30,r24
    movw r28,r22
    ldi r18,4
    ldi r19,lo8(weights_in)
    ldi r20,hi8(weights_in)
    ldi r21,2 * HIDDEN
.Lallocate:
    push r1
    dec r21
    brne .Lallocate
.Lposition:
    ld r21,Z+
    tst r21
    breq .Lnext_position
    movw r22,r30
    ldi r24,HIDDEN
    mul r21,r24
    movw r30,r0
    clr r1
    add r30,r19
    adc r31,r20
    in r26,0x3d
    in r27,0x3e
    adiw r26,1
.Laccumulate:
    lpm r21,Z+
    mov r25,r21
    lsl r25
    sbc r25,r25
    ld r16,X+
    ld r17,X
    add r16,r21
    adc r17,r25
    st X,r17
    st -X,r16
    adiw r26,2
    dec r24
    brne .Laccumulate
    movw r30,r22
.Lnext_position:
    subi r19,lo8(-(VOCAB * HIDDEN))
    sbci r20,hi8(-(VOCAB * HIDDEN))
    dec r18
    brne .Lposition

    ldi r30,lo8(weights_out)
    ldi r31,hi8(weights_out)
    ldi r25,CLASSES
.Lclass:
    in r26,0x3d
    in r27,0x3e
    adiw r26,1
    ldi r24,HIDDEN
    clr r20
    clr r21
    clr r22
    clr r23
.Ldot:
    ld r16,X+
    ld r17,X+
    lpm r18,Z+
    sbrc r17,7
    rjmp .Lskip
    clr r19
    sbrc r18,7
    com r19
    // weight * low(hidden), followed by weight * high(hidden) shifted 8.
    mulsu r18,r16
    add r20,r0
    adc r21,r1
    sbrs r1,7
    clr r19
    adc r22,r19
    adc r23,r19
    mulsu r18,r17
    clr r19
    sbrc r1,7
    com r19
    add r21,r0
    adc r22,r1
    adc r23,r19
.Lskip:
    dec r24
    brne .Ldot
    st Y+,r20
    st Y+,r21
    st Y+,r22
    st Y+,r23
    dec r25
    brne .Lclass
    clr r1
    ldi r24,2 * HIDDEN
.Lfree:
    pop r0
    dec r24
    brne .Lfree
    pop r29
    pop r28
    pop r17
    pop r16
    ret
.size infer,.-infer
