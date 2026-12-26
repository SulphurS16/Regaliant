//! Which of the numbers in the game's own programs for the card stand for a frame of the console's (`known::MENDS`): each program by its mark (`known::id`), then the instructions by their place, the operand,
//! what becomes of it. Made by a script from the list of what was found by reading and stepping them (docs/native/ENGINE.md, "What else went by the frame"); nothing of the programs themselves is here.

use rdna::translate::{How, Mend};

const LIT: u16 = rdna::OP_LITERAL;
const VCC_HI: u16 = rdna::OP_VCC_HI;
const V: u16 = rdna::OP_VGPR0;
/// (The texel's place is in v4 and v5 at every one of the water's instructions.)
const TEXEL: [u8; 2] = [4, 5];
const WET3: How = How::Random { less: 3, texel: TEXEL };
const WET5: How = How::Random { less: 5, texel: TEXEL };
const ROUGH: How = How::RandomShort { texel: TEXEL };
const fn m(pc: u32, operand: u16, how: How) -> Mend {
    Mend { pc, operand, how }
}

#[rustfmt::skip]
pub const MENDS: &[(u64, &[Mend])] = &[
    // vgdisplacement_update_4b81e003
    (0xa495_6e38_2357_40fa, &[m(0x1a8, LIT, How::Share), m(0x458, LIT, How::Kept), m(0x464, LIT, How::Share), m(0x4a0, LIT, How::Share), m(0x4a8, LIT, How::Share)]),
    // cs_update_5fa18bfb
    (0x7ba5_7fa2_370e_2615, &[m(0x5ec, VCC_HI, How::Over), m(0x6f0, V + 12, WET3), m(0x704, V + 10, How::HalfShort), m(0x6cc, V + 13, ROUGH), m(0x6b0, V + 14, ROUGH)]),
    // cs_update_ffd39423
    (0x95ae_6a24_51fb_3bdd, &[m(0x5ec, VCC_HI, How::Over), m(0x6f4, V + 12, WET5), m(0x708, V + 10, How::HalfShort), m(0x6d0, V + 13, ROUGH), m(0x6b4, V + 14, ROUGH)]),
    // cs_update_513f5ef8
    (0xa7dd_5191_6563_0c54, &[m(0xe68, VCC_HI, How::Over), m(0xf64, V + 6, WET5), m(0xfb0, V + 13, How::HalfShort), m(0xf38, V + 11, ROUGH), m(0xf3c, V + 12, ROUGH)]),
    // cs_update_c223aef0
    (0x7976_2f2f_32d0_e44d, &[m(0xe68, VCC_HI, How::Over), m(0xf60, V + 6, WET3), m(0xfa8, V + 13, How::HalfShort), m(0xf34, V + 11, ROUGH), m(0xf38, V + 12, ROUGH)]),
    // cs_update_0d56d74f
    (0x2809_d5a1_d313_47d9, &[m(0x410, V + 15, How::HalfShort), m(0x4d8, V + 10, ROUGH), m(0x4a8, V + 10, ROUGH)]),
    // cs_update_6fe0a23c
    (0x5d99_544f_321d_de5e, &[m(0x4c8, V + 13, WET5)]),
    // particles: crow_swarm, wing_l_1
    (0xa1a4_c862_d470_58dd, &[m(0x1cc, 9, How::Added), m(0x904, V + 16, How::Added)]),
    // particles: crow_swarm, wing_r_1
    (0xe673_26d5_c9be_43c8, &[m(0x1cc, 9, How::Added), m(0x904, V + 16, How::Added)]),
    // particles: crow_swarm, tail
    (0x4dfb_6c4d_009c_1ec2, &[m(0x558, 9, How::Added), m(0x8fc, V + 28, How::Added)]),
    // particles: crow_swarm, wing_l_2
    (0xc0ca_7979_3797_5c2b, &[m(0x1cc, 9, How::Added), m(0x93c, V + 16, How::Added)]),
    // particles: crow_swarm, body
    (0x53d8_a9c4_9027_cf1b, &[m(0x4f8, 9, How::Added), m(0x88c, V + 4, How::Added)]),
    // particles: crow_swarm, head
    (0x4e1c_b38d_99fc_c33b, &[m(0x544, 9, How::Added), m(0x8b4, V + 12, How::Added)]),
    // particles: crow_swarm, beak
    (0xa468_0bfc_3a97_81c9, &[m(0x4e8, 9, How::Added), m(0x8c8, V + 16, How::Added)]),
    // particles: crow_swarm, wing_r_2
    (0x70bc_9505_4bef_e26d, &[m(0x1cc, 9, How::Added), m(0x934, V + 16, How::Added)]),
    // particles: oldone_birds_01, body_move_in_circle
    (0x1128_82be_fc34_74be, &[m(0x224, 1, How::Added), m(0x350, V + 28, How::Added)]),
    // particles: oldone_birds_01, head
    (0x58d5_8b6d_0fb5_c3d0, &[m(0x1f8, 1, How::Added), m(0x320, V + 32, How::Added)]),
    // particles: oldone_birds_01, tail
    (0x62fe_c675_d788_3ed7, &[m(0x284, 6, How::Added), m(0x38c, V + 37, How::Added)]),
    // particles: oldone_birds_01, wing_l_1
    (0x0f2a_fd1b_7b12_02c7, &[m(0x258, 6, How::Added), m(0x3ac, V + 5, How::Added)]),
    // particles: oldone_birds_01, wing_l_2
    (0x0ad6_e78a_7e09_8f7c, &[m(0x258, 6, How::Added), m(0x3e0, V + 5, How::Added)]),
    // particles: oldone_birds_01, wing_r_1
    (0xaf8c_ec3f_d72f_b126, &[m(0x258, 6, How::Added), m(0x3ac, V + 5, How::Added)]),
    // particles: oldone_birds_01, wing_r_2
    (0xdf84_9957_b6ec_e2f5, &[m(0x258, 6, How::Added), m(0x3e0, V + 5, How::Added)]),
    // particles: birds_cam0040_1101_0000, flyingBird_body
    (0xc85c_c69b_df01_aabd, &[m(0x220, 1, How::Added), m(0x2cc, V + 25, How::Added)]),
    // particles: birds_cam0040_1101_0000, head
    (0x75ef_a12c_9cdb_2b3d, &[m(0x1fc, 1, How::Added), m(0x2bc, V + 34, How::Added)]),
    // particles: birds_cam0040_1101_0000, tail
    (0x4db6_849e_58db_9e6d, &[m(0x214, 1, How::Added), m(0x318, V + 37, How::Added)]),
    // particles: birds_cam0040_1101_0000, wing_l_1
    (0xd76b_2496_e87c_a666, &[m(0x228, 1, How::Added), m(0x33c, V + 6, How::Added)]),
    // particles: birds_cam0040_1101_0000, wing_l_2
    (0x0e7d_db52_1df2_2f36, &[m(0x220, 17, How::Added), m(0x350, V + 6, How::Added)]),
    // particles: birds_cam0040_1101_0000, wing_r_1
    (0x62b1_7f4e_d917_7cdf, &[m(0x218, 1, How::Added), m(0x334, V + 6, How::Added)]),
    // particles: birds_cam0040_1101_0000, wing_r_2
    (0xfb27_b237_e112_8baf, &[m(0x220, 17, How::Added), m(0x350, V + 6, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, flyingBird_body
    (0xc1b1_0f60_427b_1d93, &[m(0x210, 1, How::Added), m(0x2bc, V + 36, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, head
    (0x45dc_1690_a08a_1e39, &[m(0x1dc, 1, How::Added), m(0x2a0, V + 26, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, tail
    (0xebd3_82f4_784f_37ad, &[m(0x1ec, 9, How::Added), m(0x2f0, V + 32, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, wing_l_1
    (0x77da_f232_abc4_c944, &[m(0x204, 1, How::Added), m(0x328, V + 4, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, wing_l_2
    (0xd46d_8892_1f21_c629, &[m(0x228, 17, How::Added), m(0x358, V + 6, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, wing_r_1
    (0xaf10_3904_40f0_8a6f, &[m(0x220, 1, How::Added), m(0x334, V + 6, How::Added)]),
    // particles: birds_cam0060_1101_0000_nolgt, wing_r_2
    (0x5350_c482_76ce_2280, &[m(0x228, 17, How::Added), m(0x358, V + 6, How::Added)]),
    // particles: body_dust_burst_lg_01 and 0 more, ring of dust
    (0x0c59_5b54_612c_63fa, &[m(0x194, V + 6, How::Slowed(417)), m(0x19c, V + 6, How::Slowed(417)), m(0x1a0, V + 6, How::Slowed(417))]),
    // particles: body_dust_burst_med_01 and 0 more, ring of dust
    (0x9b0f_4237_10e4_f344, &[m(0x194, V + 6, How::Slowed(417)), m(0x19c, V + 6, How::Slowed(417)), m(0x1a0, V + 6, How::Slowed(417))]),
    // particles: body_dust_burst_lg_black_skeleton_a23_backstab_bh and 48 more, ring of dust
    (0xac47_e17c_d525_2ad8, &[m(0x1cc, V + 6, How::Slowed(417)), m(0x1d0, V + 6, How::Slowed(417)), m(0x1d4, V + 6, How::Slowed(417))]),
    // particles: body_dust_burst_xl_01 and 0 more, ring of dust
    (0xe293_1647_e91c_4d3a, &[m(0x194, V + 6, How::Slowed(417)), m(0x19c, V + 6, How::Slowed(417)), m(0x1a0, V + 6, How::Slowed(417))]),
    // particles: stepattack_aoe_burst_dust_01 and 3 more, ring of dust
    (0x3f26_2705_a59a_69ea, &[m(0x194, V + 6, How::Slowed(417)), m(0x19c, V + 6, How::Slowed(417)), m(0x1a0, V + 6, How::Slowed(417))]),
    // particles: stepattack_aoe_burst_blood_01 and 5 more, ring of dust
    (0xb9ae_b48c_044f_6a02, &[m(0x194, V + 6, How::Slowed(417)), m(0x19c, V + 6, How::Slowed(417)), m(0x1a0, V + 6, How::Slowed(417))]),
    // particles: stepattack_aoe_burst_flesh_01 and 0 more, ring of dust
    (0xbaa7_b914_ba1d_70e2, &[m(0x194, V + 10, How::Slowed(417)), m(0x198, V + 10, How::Slowed(417)), m(0x1a0, V + 10, How::Slowed(417))]),
    // particles: magma_drips, a drop on the arm
    (0x2e76_ccc8_554d_51aa, &[m(0xb10, LIT, How::OverWhere(36))]),
    // particles: magma_drips, a drop on the arm
    (0xe555_b869_8200_0da8, &[m(0xacc, LIT, How::OverWhere(36))]),
    // particles: magma_drips, a drop on the arm
    (0xf3ba_f950_a03b_b219, &[m(0xba0, LIT, How::OverWhere(0))]),
    // particles: magma_drips, a drop on the arm
    (0x03d1_3e1e_1060_5ba3, &[m(0xb34, LIT, How::OverWhere(36))]),
    // particles: magma_drips, a drop on the arm
    (0x43d4_81c5_af97_6d05, &[m(0xba0, LIT, How::OverWhere(0))]),
    // particles: magma_drips, a drop on the arm
    (0xf0c7_f42d_c380_8be3, &[m(0xb34, LIT, How::OverWhere(36))]),
    // particles: magma_drips, a drop on the arm
    (0xa386_b57a_5140_fe73, &[m(0xb34, LIT, How::OverWhere(36))]),
    // particles: magma_drips, a drop on the arm
    (0xfb3f_c9e7_bc75_b3b1, &[m(0xae4, LIT, How::OverWhere(36))]),
];
