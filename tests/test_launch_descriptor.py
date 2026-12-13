import struct,unittest
from ember.bindings.launch_descriptor import LaunchDescriptor, StructuredLaunchDescriptor

def wire(roles=(0,2,1,-1)):
    values=[1,123,4,1,1,32,20,1,80,1,4]
    for role in roles:
        raw=bytes(8) if role>=0 else struct.pack('<f',1e-6)
        values.extend((role,len(raw),*raw))
    return values

class LaunchDescriptorTests(unittest.TestCase):
    def test_backend_roles_bind_current_addresses_and_preserve_scalar(self):
        descriptor=LaunchDescriptor.from_backend(wire())
        self.assertEqual(descriptor.geometry,(32,20,1,4,1,1,80))
        bound=descriptor.bind({0:4096,1:8192,2:12288})
        self.assertEqual([struct.unpack('<Q',b)[0] for b in bound[:3]],[4096,12288,8192])
        self.assertEqual(bound[3],struct.pack('<f',1e-6))
        self.assertEqual(descriptor.arguments[0],bytes(8))

    def test_fused_role_order_differs_without_runtime_guessing_abi(self):
        descriptor=LaunchDescriptor.from_backend(wire((0,1,2,-1)))
        self.assertEqual([struct.unpack('<Q',b)[0] for b in descriptor.bind({0:16,1:32,2:48})[:3]],[16,32,48])

    def test_library_identity_is_preserved(self):
        values=wire();values[0]=2
        self.assertTrue(LaunchDescriptor.from_backend(values).library_kernel)
        self.assertFalse(LaunchDescriptor.from_backend(wire()).library_kernel)

    def test_current_function_abi_mismatch_rejected(self):
        descriptor=LaunchDescriptor.from_backend(wire())
        descriptor.check_abi(((0,8),(8,8),(16,8),(24,4)))
        with self.assertRaises(ValueError):descriptor.check_abi(((0,8),(8,8),(16,8),(24,8)))

    def test_truncated_descriptor_and_missing_resources_rejected(self):
        with self.assertRaises(ValueError):LaunchDescriptor.from_backend(wire()[:-1])
        descriptor=LaunchDescriptor.from_backend(wire())
        for address in (0,-1,2**64,None):
            with self.assertRaises(ValueError):descriptor.bind({0:16,1:32,2:address})

    def test_structured_backend_slots_bind_inside_aggregate(self):
        raw = bytearray(72)
        struct.pack_into('<qII', raw, 16, 2048, 16, 2)
        struct.pack_into('<f', raw, 32, 1e-6)
        values = [3, 123, 1, 1, 1, 128, 1, 1, 0, 1, 1,
                  len(raw), *raw, 4,
                  0, 0, 0, 1, 8, -4096, 2, 40, 0, 3, 48, 0]
        desc = StructuredLaunchDescriptor.from_backend(values)
        desc.check_abi(((0, 72),))
        self.assertEqual(desc.geometry, (128, 1, 1, 1, 1, 1, 0))
        bound, = desc.bind({0: 0x10000, 1: 0x20000,
                            2: 0x30000, 3: 0x40000})
        self.assertEqual(tuple(struct.unpack_from('<Q', bound, offset)[0]
                               for offset in (0, 8, 40, 48)),
                         (0x10000, 0x1f000, 0x30000, 0x40000))
        self.assertEqual(bound[16:40], raw[16:40])
        self.assertEqual(desc.arguments[0], bytes(raw))
        with self.assertRaises(ValueError): desc.bind({0: 1, 1: 2, 2: 3})
        with self.assertRaises(ValueError): desc.check_abi(((0, 64),))
        overlapping = values.copy(); overlapping[-8] = 4
        with self.assertRaises(ValueError): StructuredLaunchDescriptor.from_backend(overlapping)

if __name__=='__main__':unittest.main()
